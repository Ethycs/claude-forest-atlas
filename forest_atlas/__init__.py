"""
Forest Atlas: accumulated-index document synthesis with information-theoretic pruning.

Usage:
    from forest_atlas import ForestAtlasSynthesis, ForestBuilder, OllamaProvider
    from forest_atlas.accumulator import AccumulatedIndexBuilder
    from forest_atlas.cli import run
"""

from .strategy import ForestAtlasSynthesis
from .builder import ForestBuilder
from .accumulator import AccumulatedIndexBuilder, AccumulatedIndex, TopicCluster
from .models import AtlasForest, AtlasTree, AtlasTreeNode, PrunedForest
from .provider import OllamaProvider, MockModelProvider, ModelProvider
from .graph_types import EnrichedSegment, EdgeType, EDGE_TYPE_PRIORITY

__all__ = [
    "ForestAtlasSynthesis",
    "ForestBuilder",
    "AccumulatedIndexBuilder",
    "AccumulatedIndex",
    "TopicCluster",
    "AtlasForest",
    "AtlasTree",
    "AtlasTreeNode",
    "PrunedForest",
    "OllamaProvider",
    "MockModelProvider",
    "ModelProvider",
    "EnrichedSegment",
    "EdgeType",
    "EDGE_TYPE_PRIORITY",
]
