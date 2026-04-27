#!/usr/bin/env python3
"""
Optimal Accumulated Forest
===========================
Importance-anchored recursive tree building.

Pass 1: Find highest-importance segments as roots.
        K is adaptive: add roots until importance drops below threshold.
Pass 2: Assign every segment to its nearest root (IDF-cosine).
Pass 3: Within each cluster, recurse (find sub-roots, assign, recurse).
        Stop when no sub-root is important enough relative to cluster.
Pass 4: Prim's forest within each leaf cluster, doc-order sort.

Cost: O(n · k · depth) per document. Linear, not cubic.
No eigendecomposition, no neural models.
"""

import logging
import math
from collections import Counter, defaultdict
from typing import Dict, List, Set

import networkx as nx

from .graph_types import EnrichedSegment
from .importance import ImportanceCalculator
from .builder import ForestBuilder

logger = logging.getLogger(__name__)


class OptimalAccumulatedForest:
    """
    Recursive importance-anchored document tree.

    At each level:
      1. Score all segments by IDF importance
      2. Select roots: segments whose importance > root_fraction * max
      3. Assign others to nearest root by IDF-cosine
      4. Recurse within each cluster
      5. Stop when cluster is small or no sub-root is prominent enough
    """

    def __init__(
        self,
        root_fraction: float = 0.4,
        min_cluster_size: int = 4,
        tau: float = 0.2,
        max_depth: int = 6,
    ):
        """
        Args:
            root_fraction: a segment is a root if its importance >= this
                fraction of the cluster's max importance. Lower = more roots.
            min_cluster_size: don't split clusters smaller than this
            tau: pruning threshold for Prim's at the leaves
            max_depth: maximum recursion depth
        """
        self.root_fraction = root_fraction
        self.min_cluster_size = min_cluster_size
        self.tau = tau
        self.max_depth = max_depth
        self.calc = ImportanceCalculator()

    def build(
        self,
        segments: Dict[str, EnrichedSegment],
        graph: nx.DiGraph,
    ) -> List[List[str]]:
        """
        Build the optimal tree. Returns topic lists in document order.
        """
        if len(segments) < self.min_cluster_size:
            return [list(segments.keys())]

        # Compute IDF vectors once (reused at all levels)
        idf, token_sets = self.calc.compute_idf(segments)
        tfidf = self._tfidf_vectors(segments, idf)
        norms = {sid: math.sqrt(sum(v * v for v in vec.values()))
                 for sid, vec in tfidf.items()}

        # Compute importance once
        importance = self.calc.calculate_global_importance(graph, segments)
        max_imp = max(importance.values()) if importance else 1.0
        if max_imp > 0:
            importance = {k: v / max_imp for k, v in importance.items()}

        doc_order = {sid: i for i, sid in enumerate(segments.keys())}

        # Recursive split
        sids = list(segments.keys())
        leaf_groups = self._recursive_split(
            sids, importance, tfidf, norms, depth=0,
        )

        # Prim's forest within each leaf group
        builder = ForestBuilder(self.calc)
        final_topics = []

        for group_sids in leaf_groups:
            st_segs = {sid: segments[sid] for sid in group_sids if sid in segments}
            if len(st_segs) < 3:
                final_topics.append(sorted(group_sids, key=lambda s: doc_order.get(s, 0)))
                continue

            sub_graph = self._extract_subgraph(graph, group_sids)
            max_t = max(2, min(6, len(st_segs) // 8))
            forest = builder.build_forest(
                sub_graph, st_segs,
                max_trees=max_t, min_root_importance=0.1,
            )
            if self.tau > 0:
                pruned = builder.prune_forest(forest, self.tau, source_graph=sub_graph)
                forest = pruned.forest

            for tree in forest.trees:
                tree_sids = [n.segment_id for n in tree.iter_dfs()]
                final_topics.append(sorted(tree_sids, key=lambda s: doc_order.get(s, 0)))

            if forest.orphan_nodes:
                final_topics.append(sorted(
                    forest.orphan_nodes, key=lambda s: doc_order.get(s, 0)
                ))

        total_segs = sum(len(t) for t in final_topics)
        logger.info(
            f"Built {len(final_topics)} groups from {len(segments)} segments "
            f"({len(leaf_groups)} leaf clusters, {total_segs} total)"
        )
        return final_topics

    def _recursive_split(
        self,
        sids: List[str],
        importance: Dict[str, float],
        tfidf: Dict[str, Dict[str, float]],
        norms: Dict[str, float],
        depth: int,
    ) -> List[List[str]]:
        """
        Recursively partition segments by importance-anchored assignment.

        1. Find roots: highest-importance segments in this cluster
        2. Assign each non-root to its nearest root (IDF-cosine)
        3. Recurse within each cluster if it's large enough
        """
        n = len(sids)
        if n < self.min_cluster_size * 2 or depth >= self.max_depth:
            return [sids]

        # Find cluster-local max importance
        local_imps = {sid: importance.get(sid, 0.0) for sid in sids}
        local_max = max(local_imps.values()) if local_imps else 0.0
        if local_max <= 0:
            return [sids]

        # Select roots: top segments by importance, enforcing diversity.
        # Max roots scales as sqrt(n) -- a 100-seg cluster gets ~5 roots,
        # a 400-seg cluster gets ~10. This prevents oversplitting.
        max_roots = max(2, min(int(math.sqrt(n)), n // self.min_cluster_size))
        threshold = self.root_fraction * local_max
        sorted_sids = sorted(sids, key=lambda s: local_imps[s], reverse=True)

        roots: List[str] = []
        for sid in sorted_sids:
            if local_imps[sid] < threshold:
                break
            if len(roots) >= max_roots:
                break
            # Diversity check
            too_similar = False
            for r in roots:
                sim = self._cosine(tfidf.get(sid, {}), tfidf.get(r, {}),
                                   norms.get(sid, 0), norms.get(r, 0))
                if sim > 0.8:
                    too_similar = True
                    break
            if not too_similar:
                roots.append(sid)

        if len(roots) <= 1:
            return [sids]

        logger.info(
            f"{'  ' * depth}depth={depth}: {n} segs -> {len(roots)} roots "
            f"(threshold={threshold:.3f})"
        )

        # Assign each non-root to its nearest root
        clusters: Dict[str, List[str]] = {r: [r] for r in roots}
        root_set = set(roots)

        for sid in sids:
            if sid in root_set:
                continue
            best_root = roots[0]
            best_sim = -1.0
            vec = tfidf.get(sid, {})
            n_sid = norms.get(sid, 0)
            for r in roots:
                sim = self._cosine(vec, tfidf.get(r, {}), n_sid, norms.get(r, 0))
                if sim > best_sim:
                    best_sim = sim
                    best_root = r
            clusters[best_root].append(sid)

        # Recurse into each cluster
        result = []
        for root, cluster_sids in clusters.items():
            if len(cluster_sids) < self.min_cluster_size * 2:
                result.append(cluster_sids)
            else:
                sub = self._recursive_split(
                    cluster_sids, importance, tfidf, norms, depth + 1,
                )
                result.extend(sub)

        return result

    # -- Helpers --

    def _cosine(self, vec_a, vec_b, norm_a, norm_b):
        if norm_a == 0 or norm_b == 0:
            return 0.0
        dot = sum(vec_a[w] * vec_b.get(w, 0) for w in vec_a if w in vec_b)
        return dot / (norm_a * norm_b)

    def _tfidf_vectors(self, segments, idf):
        result = {}
        for sid, seg in segments.items():
            text = seg.metadata.get("context", seg.content) if seg.tag in ("CODE", "MATH") else seg.content
            words = [w.lower() for w in text.split() if len(w) > 3]
            tf = Counter(words)
            result[sid] = {w: count * idf.get(w, 1.0) for w, count in tf.items()}
        return result

    def _extract_subgraph(self, graph, sids):
        sid_set = set(sids)
        sub = nx.DiGraph()
        for sid in sid_set:
            if graph.has_node(sid):
                sub.add_node(sid)
        for u, v, data in graph.edges(data=True):
            if u in sid_set and v in sid_set:
                sub.add_edge(u, v, **data)
        return sub
