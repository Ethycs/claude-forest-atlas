#!/usr/bin/env python3
"""
LLM-Driven Accumulated Index
==============================
Each recursion level is a READ of the document by the LLM.

Pass 1: LLM reads segment previews → identifies main themes
Pass 2: LLM reads each theme → identifies sub-themes
Pass 3: Prim's within each leaf cluster

The LLM understands conversation turns, implicit structure,
and thematic boundaries that IDF/cosine can't see.
"""

import json
import logging
import math
from typing import Dict, List, Optional

import networkx as nx

from .graph_types import EnrichedSegment
from .importance import ImportanceCalculator
from .builder import ForestBuilder
from .provider import ModelProvider

logger = logging.getLogger(__name__)

# Max segments to show the LLM per prompt
_MAX_PREVIEWS = 40
_PREVIEW_LEN = 200


class LLMAccumulatedForest:
    """
    LLM-driven recursive tree building.

    At each level, the LLM reads segment previews and outputs
    theme assignments. This replaces IDF-cosine clustering with
    semantic understanding.
    """

    def __init__(
        self,
        model_provider: ModelProvider,
        min_cluster_size: int = 6,
        max_depth: int = 3,
        tau: float = 0.2,
    ):
        self.llm = model_provider
        self.min_cluster_size = min_cluster_size
        self.max_depth = max_depth
        self.tau = tau
        self.calc = ImportanceCalculator()
        self.llm_calls = 0

    def build(
        self,
        segments: Dict[str, EnrichedSegment],
        graph: nx.DiGraph,
    ) -> List[List[str]]:
        """Build tree via LLM-driven recursive accumulation."""
        if len(segments) < self.min_cluster_size:
            return [list(segments.keys())]

        importance = self.calc.calculate_global_importance(graph, segments)
        max_imp = max(importance.values()) if importance else 1.0
        if max_imp > 0:
            importance = {k: v / max_imp for k, v in importance.items()}

        doc_order = {sid: i for i, sid in enumerate(segments.keys())}
        sids = list(segments.keys())

        self.llm_calls = 0

        # LLM-driven recursive split
        leaf_groups = self._recursive_split(sids, segments, importance, depth=0)

        # Prim's at leaves
        builder = ForestBuilder(self.calc)
        final_topics = []

        for group_sids in leaf_groups:
            st_segs = {sid: segments[sid] for sid in group_sids if sid in segments}
            if len(st_segs) < 3:
                final_topics.append(sorted(group_sids, key=lambda s: doc_order.get(s, 0)))
                continue

            sub_graph = self._extract_subgraph(graph, group_sids)
            max_t = max(2, min(6, len(st_segs) // 8))
            forest = builder.build_forest(sub_graph, st_segs, max_trees=max_t, min_root_importance=0.1)
            if self.tau > 0:
                pruned = builder.prune_forest(forest, self.tau, source_graph=sub_graph)
                forest = pruned.forest

            for tree in forest.trees:
                tree_sids = [n.segment_id for n in tree.iter_dfs()]
                final_topics.append(sorted(tree_sids, key=lambda s: doc_order.get(s, 0)))
            if forest.orphan_nodes:
                final_topics.append(sorted(forest.orphan_nodes, key=lambda s: doc_order.get(s, 0)))

        logger.info(
            f"LLM accumulator: {len(final_topics)} groups, "
            f"{self.llm_calls} LLM calls"
        )
        return final_topics

    def _recursive_split(
        self,
        sids: List[str],
        segments: Dict[str, EnrichedSegment],
        importance: Dict[str, float],
        depth: int,
    ) -> List[List[str]]:
        """Ask LLM to identify themes, assign segments, recurse."""
        n = len(sids)
        if n < self.min_cluster_size * 2 or depth >= self.max_depth:
            return [sids]

        # Build preview of top segments for LLM
        sorted_by_imp = sorted(sids, key=lambda s: importance.get(s, 0), reverse=True)
        preview_sids = sorted_by_imp[:_MAX_PREVIEWS]

        previews = []
        for i, sid in enumerate(preview_sids):
            seg = segments[sid]
            tag = seg.tag
            text = seg.content[:_PREVIEW_LEN].replace("\n", " ")
            previews.append(f"[{i}] ({tag}) {text}")

        # Ask LLM to identify themes
        prompt = (
            f"You are analyzing a document with {n} segments. "
            f"Below are the {len(previews)} most important segments.\n\n"
            + "\n".join(previews) + "\n\n"
            f"Identify the {min(max(2, int(math.sqrt(n/4))), 8)} main distinct themes "
            f"in this content. For each theme, give a short label and list which "
            f"segment numbers [0]-[{len(previews)-1}] belong to it.\n\n"
            f"Respond in this exact format, one theme per line:\n"
            f"THEME: label | segments: 0, 3, 5, 7\n"
            f"THEME: label | segments: 1, 2, 4, 6\n"
        )

        self.llm_calls += 1
        response = self.llm.generate(prompt, max_tokens=500)

        # Parse LLM response into theme assignments
        theme_assignments = self._parse_themes(response, preview_sids, len(previews))

        if len(theme_assignments) <= 1:
            return [sids]

        logger.info(
            f"{'  ' * depth}depth={depth}: LLM found {len(theme_assignments)} themes "
            f"from {n} segments"
        )

        # Assign non-preview segments to nearest theme by IDF cosine
        # (cheaper than sending all segments to LLM)
        idf, _ = self.calc.compute_idf(
            {sid: segments[sid] for sid in sids}
        )
        clusters = self._assign_remaining(
            sids, theme_assignments, segments, idf
        )

        # Recurse
        result = []
        for cluster_sids in clusters.values():
            if len(cluster_sids) < self.min_cluster_size * 2:
                result.append(cluster_sids)
            else:
                sub = self._recursive_split(cluster_sids, segments, importance, depth + 1)
                result.extend(sub)

        return result

    def _parse_themes(
        self, response: str, preview_sids: List[str], n_previews: int
    ) -> Dict[str, List[str]]:
        """Parse LLM response into theme -> segment_id mapping."""
        themes: Dict[str, List[str]] = {}

        for line in response.split("\n"):
            line = line.strip()
            if not line.startswith("THEME:"):
                continue

            parts = line.split("|")
            if len(parts) < 2:
                continue

            label = parts[0].replace("THEME:", "").strip()
            seg_part = parts[1].replace("segments:", "").strip()

            try:
                indices = [int(x.strip()) for x in seg_part.split(",") if x.strip().isdigit()]
            except ValueError:
                continue

            assigned_sids = []
            for idx in indices:
                if 0 <= idx < len(preview_sids):
                    assigned_sids.append(preview_sids[idx])

            if assigned_sids:
                themes[label] = assigned_sids

        return themes

    def _assign_remaining(
        self,
        all_sids: List[str],
        theme_assignments: Dict[str, List[str]],
        segments: Dict[str, EnrichedSegment],
        idf: Dict[str, float],
    ) -> Dict[str, List[str]]:
        """Assign non-preview segments to nearest theme by IDF cosine."""
        from collections import Counter

        # Build theme centroids from assigned segments
        theme_vectors: Dict[str, Dict[str, float]] = {}
        for label, assigned_sids in theme_assignments.items():
            centroid: Dict[str, float] = Counter()
            for sid in assigned_sids:
                seg = segments.get(sid)
                if not seg:
                    continue
                text = seg.metadata.get("context", seg.content) if seg.tag in ("CODE", "MATH") else seg.content
                for w in text.lower().split():
                    if len(w) > 3:
                        centroid[w] += idf.get(w, 1.0)
            theme_vectors[label] = dict(centroid)

        # Compute norms
        theme_norms = {
            label: math.sqrt(sum(v * v for v in vec.values()))
            for label, vec in theme_vectors.items()
        }

        # Already assigned
        assigned = set()
        clusters: Dict[str, List[str]] = {}
        for label, sids in theme_assignments.items():
            clusters[label] = list(sids)
            assigned.update(sids)

        # Assign remaining
        for sid in all_sids:
            if sid in assigned:
                continue

            seg = segments.get(sid)
            if not seg:
                continue

            text = seg.metadata.get("context", seg.content) if seg.tag in ("CODE", "MATH") else seg.content
            words = {w.lower() for w in text.split() if len(w) > 3}

            best_label = list(clusters.keys())[0]
            best_sim = -1.0

            for label, tvec in theme_vectors.items():
                tn = theme_norms.get(label, 0)
                if tn == 0:
                    continue
                dot = sum(tvec.get(w, 0) for w in words)
                wn = math.sqrt(sum(idf.get(w, 1.0) ** 2 for w in words)) if words else 0
                if wn == 0:
                    continue
                sim = dot / (tn * wn)
                if sim > best_sim:
                    best_sim = sim
                    best_label = label

            clusters[best_label].append(sid)

        return clusters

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
