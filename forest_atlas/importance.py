#!/usr/bin/env python3
"""
Importance calculator for Forest Atlas.

Primary signal: TF-ISF (term frequency * inverse segment frequency),
which is the exact self-information of each segment's content.

Secondary signal: structural importance from graph edge types.

Redundancy discount uses IDF-weighted overlap instead of raw Jaccard,
making it a TF-IDF cosine similarity which is information-theoretically
correct for the marginal distribution.
"""

import logging
import math
from collections import Counter
from typing import Dict, Set, Tuple

import networkx as nx

from .graph_types import EdgeType, EnrichedSegment, EDGE_TYPE_PRIORITY

logger = logging.getLogger(__name__)


class ImportanceCalculator:
    """
    Calculates segment importance using TF-ISF (information content)
    combined with structural graph signals.
    """

    def __init__(self, content_weight: float = 0.7, structure_weight: float = 0.3):
        """
        Args:
            content_weight: weight for IDF-based content importance
            structure_weight: weight for graph-structural importance
        """
        self.content_weight = content_weight
        self.structure_weight = structure_weight

    def calculate_global_importance(
        self,
        graph: nx.DiGraph,
        segments: Dict[str, EnrichedSegment],
    ) -> Dict[str, float]:
        """
        Calculate importance combining:
          - TF-ISF content information (self-information of each segment)
          - Structural importance (PageRank + edge-type weighting)

        TF-ISF is the information-theoretically exact scoring:
          ISF(w) = log(N / sf(w))  where sf(w) = segments containing w
          importance(s) = sum_{w in s} tf(w,s) * ISF(w)

        This equals the total self-information of the segment's terms.
        """
        if not segments:
            return {}

        content_imp = self._content_importance(segments)
        structure_imp = self._structural_importance(graph, segments)

        importance = {}
        for seg_id in segments:
            importance[seg_id] = (
                self.content_weight * content_imp.get(seg_id, 0.0)
                + self.structure_weight * structure_imp.get(seg_id, 0.0)
            )

        return importance

    def compute_idf(
        self, segments: Dict[str, EnrichedSegment]
    ) -> Tuple[Dict[str, float], Dict[str, Set[str]]]:
        """
        Compute inverse segment frequency for all terms and token sets.

        Returns:
            (idf_scores, token_sets) where token_sets maps seg_id -> set of tokens
        """
        n_segments = len(segments)
        token_sets: Dict[str, Set[str]] = {}
        segment_freq: Counter = Counter()

        for seg_id, seg in segments.items():
            tokens = {t.lower() for t in seg.content.split() if len(t) > 2}
            token_sets[seg_id] = tokens
            for token in tokens:
                segment_freq[token] += 1

        # ISF = log(N / sf(w)), smoothed to avoid division by zero
        idf: Dict[str, float] = {}
        for token, sf in segment_freq.items():
            idf[token] = math.log((n_segments + 1) / (sf + 1)) + 1.0

        return idf, token_sets

    def idf_weighted_overlap(
        self,
        tokens_a: Set[str],
        tokens_b: Set[str],
        idf: Dict[str, float],
    ) -> float:
        """
        IDF-weighted overlap between two token sets.

        This is the fraction of segment A's information that is
        covered by segment B, weighted by term informativeness:

            overlap = sum_{w in A intersection B} IDF(w) / sum_{w in A} IDF(w)

        High-IDF (rare, informative) shared terms contribute more
        to overlap than common stop-word-like terms.
        """
        if not tokens_a:
            return 0.0

        shared = tokens_a & tokens_b
        if not shared:
            return 0.0

        total_info = sum(idf.get(w, 1.0) for w in tokens_a)
        shared_info = sum(idf.get(w, 1.0) for w in shared)

        return shared_info / total_info if total_info > 0 else 0.0

    def _content_importance(
        self, segments: Dict[str, EnrichedSegment]
    ) -> Dict[str, float]:
        """
        TF-ISF importance: total self-information of each segment.

            importance(s) = sum_{w in s} tf(w, s) * ISF(w) / |s|

        Normalized by segment length to avoid biasing toward long segments.
        """
        idf, token_sets = self.compute_idf(segments)

        content_imp: Dict[str, float] = {}
        for seg_id, seg in segments.items():
            words = [t.lower() for t in seg.content.split() if len(t) > 2]
            if not words:
                content_imp[seg_id] = 0.0
                continue

            tf = Counter(words)
            total_info = sum(
                count * idf.get(word, 1.0)
                for word, count in tf.items()
            )
            # Normalize by segment length (log to dampen length effect)
            content_imp[seg_id] = total_info / (1.0 + math.log(1 + len(words)))

        # Normalize to [0, 1]
        max_imp = max(content_imp.values()) if content_imp else 1.0
        if max_imp > 0:
            content_imp = {k: v / max_imp for k, v in content_imp.items()}

        return content_imp

    def _structural_importance(
        self,
        graph: nx.DiGraph,
        segments: Dict[str, EnrichedSegment],
    ) -> Dict[str, float]:
        """
        Structural importance from graph: PageRank + edge-type weighting.
        This captures positional/relational importance that content alone misses.
        """
        if not graph.number_of_nodes():
            return {sid: 0.0 for sid in segments}

        # PageRank
        try:
            pagerank = nx.pagerank(graph, weight="weight")
        except Exception:
            pagerank = {n: 1.0 / max(len(segments), 1) for n in segments}

        # Edge-type importance
        max_priority = max(EDGE_TYPE_PRIORITY.values())
        edge_imp: Dict[str, float] = {}
        for seg_id in segments:
            total = 0.0
            count = 0
            for _, _, data in graph.out_edges(seg_id, data=True):
                try:
                    etype = EdgeType(data.get("edge_type", 0))
                except ValueError:
                    etype = EdgeType.NO_RELATION
                total += EDGE_TYPE_PRIORITY.get(etype, 10) / max_priority
                count += 1
            edge_imp[seg_id] = total / max(count, 1)

        # Combine structural signals
        structural = {}
        for seg_id in segments:
            structural[seg_id] = (
                0.6 * pagerank.get(seg_id, 0.0)
                + 0.4 * edge_imp.get(seg_id, 0.0)
            )

        # Normalize
        max_s = max(structural.values()) if structural else 1.0
        if max_s > 0:
            structural = {k: v / max_s for k, v in structural.items()}

        return structural
