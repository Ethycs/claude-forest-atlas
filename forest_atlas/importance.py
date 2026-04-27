#!/usr/bin/env python3
"""
Minimal importance calculator for standalone Forest Atlas.
Uses PageRank + edge-type weighting (drops betweenness centrality
to avoid O(n*m) bottleneck).
"""

import logging
from typing import Dict

import networkx as nx

from .graph_types import EdgeType, EnrichedSegment, EDGE_TYPE_PRIORITY

logger = logging.getLogger(__name__)


class ImportanceCalculator:
    """Calculates global importance scores for segments."""

    def calculate_global_importance(
        self,
        graph: nx.DiGraph,
        segments: Dict[str, EnrichedSegment],
    ) -> Dict[str, float]:
        """
        Calculate importance combining PageRank (60%) and
        edge-type weighted importance (40%).

        Omits betweenness centrality (O(n*m)) for scalability.
        """
        if not graph.number_of_nodes():
            return {}

        # PageRank
        try:
            pagerank = nx.pagerank(graph, weight="weight")
        except Exception:
            pagerank = {n: 1.0 / len(segments) for n in segments}

        # Edge-type importance: sum of priorities on outgoing edges
        edge_imp: Dict[str, float] = {}
        max_possible = max(EDGE_TYPE_PRIORITY.values())
        for seg_id in segments:
            total = 0.0
            count = 0
            for _, _, data in graph.out_edges(seg_id, data=True):
                try:
                    etype = EdgeType(data.get("edge_type", 0))
                except ValueError:
                    etype = EdgeType.NO_RELATION
                total += EDGE_TYPE_PRIORITY.get(etype, 10) / max_possible
                count += 1
            edge_imp[seg_id] = total / max(count, 1)

        # Combine
        importance = {}
        for seg_id in segments:
            importance[seg_id] = (
                0.6 * pagerank.get(seg_id, 0.0)
                + 0.4 * edge_imp.get(seg_id, 0.0)
            )

        return importance
