#!/usr/bin/env python3
"""
Accumulated Index Model
=======================
Multi-pass document indexing that progressively discovers structure.

Pass 1 (Survey):    Read all segments, cluster by IDF-cosine similarity into K topics.
Pass 2 (Focus):     Within each topic, re-score importance conditioned on topic context.
                    Identify subtopics via second-level clustering.
Pass 3 (Structure): Build a tree within each subtopic from its local subgraph.

The result is a nested forest: topics -> subtopics -> trees, where each level
conditions on the previous, capturing I(forest; D) via the chain rule.
"""

import logging
import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from .graph_types import EdgeType, EnrichedSegment, EDGE_TYPE_PRIORITY
from .importance import ImportanceCalculator
from .builder import ForestBuilder
from .models import AtlasForest, AtlasTree, AtlasTreeNode, PrunedForest

logger = logging.getLogger(__name__)


class TopicCluster:
    """A discovered topic with its segments and subtopics."""
    def __init__(self, topic_id: int, label: str, segment_ids: List[str]):
        self.topic_id = topic_id
        self.label = label
        self.segment_ids = segment_ids
        self.subtopics: List['TopicCluster'] = []
        self.forest: Optional[AtlasForest] = None
        self.importance: float = 0.0  # average importance of segments


class AccumulatedIndex:
    """Result of multi-pass indexing."""
    def __init__(self):
        self.topics: List[TopicCluster] = []
        self.segments: Dict[str, EnrichedSegment] = {}
        self.graph: nx.DiGraph = nx.DiGraph()
        self.passes_completed: int = 0


class AccumulatedIndexBuilder:
    """
    Build document structure via progressive multi-pass indexing.

    Instead of one-shot forest construction, reads the document K times:
      Pass 1: Survey -- discover topics via IDF-cosine clustering
      Pass 2: Focus -- re-score within each topic, discover subtopics
      Pass 3: Structure -- build trees within each subtopic
    """

    def __init__(self, importance_calculator: Optional[ImportanceCalculator] = None):
        self.calc = importance_calculator or ImportanceCalculator()

    def build(
        self,
        graph: nx.DiGraph,
        segments: Dict[str, EnrichedSegment],
        n_topics: int = 5,
        n_subtopics: int = 3,
        tau: float = 0.3,
        min_cluster_size: int = 3,
    ) -> AccumulatedIndex:
        """
        Run the full multi-pass indexing pipeline.

        Args:
            n_topics: target number of top-level topics
            n_subtopics: target number of subtopics per topic
            tau: pruning threshold for final trees
            min_cluster_size: minimum segments to form a cluster
        """
        index = AccumulatedIndex()
        index.segments = segments
        index.graph = graph

        # === Pass 1: Survey — discover topics ===
        logger.info(f"Pass 1: surveying {len(segments)} segments for {n_topics} topics")
        idf, token_sets = self.calc.compute_idf(segments)
        tfidf = self._compute_tfidf_vectors(segments, idf)
        topics = self._cluster_segments(
            segments, tfidf, n_clusters=n_topics,
            min_cluster_size=min_cluster_size
        )
        index.topics = topics
        index.passes_completed = 1
        logger.info(f"Pass 1 complete: {len(topics)} topics discovered")

        # === Pass 2: Focus — re-score and discover subtopics ===
        logger.info("Pass 2: focusing on each topic")
        for topic in topics:
            topic_segs = {sid: segments[sid] for sid in topic.segment_ids if sid in segments}
            if len(topic_segs) < min_cluster_size:
                continue

            # Re-compute IDF within this topic (terms common across the whole doc
            # but rare within this topic become more important locally)
            local_idf, local_tokens = self.calc.compute_idf(topic_segs)
            local_tfidf = self._compute_tfidf_vectors(topic_segs, local_idf)

            # Compute topic-conditioned importance
            topic_graph = self._extract_subgraph(graph, topic.segment_ids)
            local_imp = self.calc.calculate_global_importance(topic_graph, topic_segs)

            topic.importance = sum(local_imp.values()) / max(len(local_imp), 1)

            # Discover subtopics
            if len(topic_segs) >= n_subtopics * min_cluster_size:
                subtopics = self._cluster_segments(
                    topic_segs, local_tfidf,
                    n_clusters=n_subtopics,
                    min_cluster_size=min_cluster_size,
                )
                topic.subtopics = subtopics
            else:
                # Too small to subdivide -- single subtopic = the whole topic
                topic.subtopics = [
                    TopicCluster(0, topic.label, topic.segment_ids)
                ]

        index.passes_completed = 2
        logger.info(f"Pass 2 complete: {sum(len(t.subtopics) for t in topics)} subtopics")

        # === Pass 3: Structure — build trees within each subtopic ===
        logger.info("Pass 3: building trees within subtopics")
        builder = ForestBuilder(self.calc)

        for topic in topics:
            for subtopic in topic.subtopics:
                sub_segs = {
                    sid: segments[sid]
                    for sid in subtopic.segment_ids
                    if sid in segments
                }
                if len(sub_segs) < 2:
                    # Single segment: trivial tree
                    if sub_segs:
                        sid = list(sub_segs.keys())[0]
                        root = AtlasTreeNode(segment_id=sid, importance=1.0)
                        tree = AtlasTree(root=root, tree_id=0, root_importance=1.0,
                                         node_count=1, max_depth=0)
                        subtopic.forest = AtlasForest(trees=[tree])
                    continue

                sub_graph = self._extract_subgraph(graph, subtopic.segment_ids)
                forest = builder.build_forest(
                    sub_graph, sub_segs,
                    max_trees=3,
                    min_root_importance=0.15,
                )
                if tau > 0:
                    pruned = builder.prune_forest(forest, tau, source_graph=sub_graph)
                    subtopic.forest = pruned.forest
                else:
                    subtopic.forest = forest

                # Promote orphans to single-node trees so they're not dropped.
                # Orphans are segments with no edges in the subgraph -- still
                # important content that belongs to this subtopic.
                if subtopic.forest and subtopic.forest.orphan_nodes:
                    imp = subtopic.forest.importance_scores
                    next_id = max((t.tree_id for t in subtopic.forest.trees), default=-1) + 1
                    for oid in subtopic.forest.orphan_nodes:
                        node_imp = imp.get(oid, 0.0)
                        root = AtlasTreeNode(segment_id=oid, importance=node_imp)
                        tree = AtlasTree(
                            root=root, tree_id=next_id,
                            root_importance=node_imp, node_count=1, max_depth=0,
                        )
                        subtopic.forest.trees.append(tree)
                        subtopic.forest.node_to_tree[oid] = next_id
                        next_id += 1
                    subtopic.forest.orphan_nodes = []

        index.passes_completed = 3
        total_trees = sum(
            len(st.forest.trees) if st.forest else 0
            for t in topics for st in t.subtopics
        )
        total_nodes = sum(
            sum(tree.node_count for tree in st.forest.trees) if st.forest else 0
            for t in topics for st in t.subtopics
        )
        logger.info(f"Pass 3 complete: {total_trees} trees, {total_nodes} nodes")

        return index

    # -- Clustering --

    def _cluster_segments(
        self,
        segments: Dict[str, EnrichedSegment],
        tfidf: Dict[str, Dict[str, float]],
        n_clusters: int,
        min_cluster_size: int,
    ) -> List[TopicCluster]:
        """
        Cluster segments by TF-IDF cosine similarity.

        Uses a simple greedy seed-expand approach (no sklearn dependency):
        1. Pick the segment with highest norm as first seed
        2. Assign each segment to nearest seed
        3. For next seed, pick the segment farthest from all current seeds
        4. Repeat until n_clusters seeds
        5. Final assignment pass
        """
        seg_ids = list(segments.keys())
        if len(seg_ids) <= n_clusters:
            return [
                TopicCluster(i, self._label_cluster({sid: segments[sid]}, tfidf), [sid])
                for i, sid in enumerate(seg_ids)
            ]

        # Compute norms
        norms = {}
        for sid, vec in tfidf.items():
            norms[sid] = math.sqrt(sum(v * v for v in vec.values())) if vec else 0.0

        # Pick seeds via maximin distance
        seeds = []
        # First seed: highest norm (most informative)
        first = max(seg_ids, key=lambda s: norms.get(s, 0.0))
        seeds.append(first)

        for _ in range(n_clusters - 1):
            best_id, best_dist = None, -1.0
            for sid in seg_ids:
                if sid in seeds:
                    continue
                min_sim = min(self._cosine(tfidf[sid], tfidf[s], norms[sid], norms[s])
                              for s in seeds)
                dist = 1.0 - min_sim
                if dist > best_dist:
                    best_dist = dist
                    best_id = sid
            if best_id:
                seeds.append(best_id)

        # Assign each segment to nearest seed
        clusters: Dict[int, List[str]] = defaultdict(list)
        for sid in seg_ids:
            best_idx = 0
            best_sim = -1.0
            for i, seed in enumerate(seeds):
                sim = self._cosine(tfidf[sid], tfidf[seed], norms[sid], norms[seed])
                if sim > best_sim:
                    best_sim = sim
                    best_idx = i
            clusters[best_idx].append(sid)

        # Build TopicCluster objects
        result = []
        topic_id = 0
        for idx in sorted(clusters.keys()):
            members = clusters[idx]
            if len(members) < min_cluster_size:
                # Merge small clusters into nearest large one
                continue
            member_segs = {sid: segments[sid] for sid in members}
            label = self._label_cluster(member_segs, tfidf)
            result.append(TopicCluster(topic_id, label, members))
            topic_id += 1

        # Assign orphans from small clusters to nearest topic
        assigned = {sid for tc in result for sid in tc.segment_ids}
        for sid in seg_ids:
            if sid not in assigned:
                best_topic = None
                best_sim = -1.0
                for tc in result:
                    for member in tc.segment_ids[:3]:  # compare to first few
                        sim = self._cosine(tfidf[sid], tfidf[member],
                                           norms[sid], norms[member])
                        if sim > best_sim:
                            best_sim = sim
                            best_topic = tc
                if best_topic:
                    best_topic.segment_ids.append(sid)

        return result

    def _label_cluster(
        self,
        segments: Dict[str, EnrichedSegment],
        tfidf: Dict[str, Dict[str, float]],
    ) -> str:
        """Generate a label from the top TF-IDF terms in the cluster."""
        term_scores: Counter = Counter()
        for sid in segments:
            vec = tfidf.get(sid, {})
            for term, score in vec.items():
                term_scores[term] += score

        top_terms = [term for term, _ in term_scores.most_common(5)]
        return " | ".join(top_terms) if top_terms else "unlabeled"

    # -- Helpers --

    def _compute_tfidf_vectors(
        self,
        segments: Dict[str, EnrichedSegment],
        idf: Dict[str, float],
    ) -> Dict[str, Dict[str, float]]:
        """Compute sparse TF-IDF vectors for each segment."""
        tfidf = {}
        for sid, seg in segments.items():
            words = [w.lower() for w in seg.content.split() if len(w) > 3]
            tf = Counter(words)
            tfidf[sid] = {w: count * idf.get(w, 1.0) for w, count in tf.items()}
        return tfidf

    def _cosine(
        self,
        vec_a: Dict[str, float],
        vec_b: Dict[str, float],
        norm_a: float,
        norm_b: float,
    ) -> float:
        if norm_a == 0 or norm_b == 0:
            return 0.0
        dot = sum(vec_a[w] * vec_b.get(w, 0.0) for w in vec_a if w in vec_b)
        return dot / (norm_a * norm_b)

    def _extract_subgraph(
        self,
        graph: nx.DiGraph,
        segment_ids: List[str],
    ) -> nx.DiGraph:
        """Extract the subgraph induced by a set of segment IDs."""
        sid_set = set(segment_ids)
        sub = nx.DiGraph()
        for sid in sid_set:
            if graph.has_node(sid):
                sub.add_node(sid, **graph.nodes[sid])
        for u, v, data in graph.edges(data=True):
            if u in sid_set and v in sid_set:
                sub.add_edge(u, v, **data)
        return sub


def print_index(index: AccumulatedIndex, max_content: int = 100):
    """Pretty-print an accumulated index."""
    segments = index.segments
    for topic in index.topics:
        print(f"\n{'='*70}")
        print(f"TOPIC {topic.topic_id}: {topic.label}")
        print(f"  {len(topic.segment_ids)} segments, "
              f"{len(topic.subtopics)} subtopics, "
              f"avg_importance={topic.importance:.3f}")

        for st in topic.subtopics:
            print(f"\n  SUBTOPIC {st.topic_id}: {st.label}")
            print(f"    {len(st.segment_ids)} segments")

            if st.forest:
                for tree in st.forest.trees:
                    root = segments.get(tree.root.segment_id)
                    tag = root.tag if root else "?"
                    preview = root.content[:max_content].replace("\n", " ") if root else ""
                    print(f"\n    Tree {tree.tree_id}: imp={tree.root_importance:.3f} "
                          f"n={tree.node_count} d={tree.max_depth} [{tag}]")
                    print(f"      {preview}...")

                    for child in tree.root.children[:3]:
                        cseg = segments.get(child.segment_id)
                        edge = child.edge_type_to_parent.name if child.edge_type_to_parent else "?"
                        ctag = cseg.tag if cseg else "?"
                        cpreview = cseg.content[:80].replace("\n", " ") if cseg else ""
                        gc = len(child.children)
                        print(f"      [{edge}] {ctag} imp={child.importance:.3f} "
                              f"({gc} children): {cpreview}...")
                    if len(tree.root.children) > 3:
                        print(f"      ... +{len(tree.root.children) - 3} more")
