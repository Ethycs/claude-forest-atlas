"""
Forest Atlas: importance-ordered tree synthesis with information-theoretic pruning.

Usage:
    from forest_atlas import ForestAtlasSynthesis, ForestBuilder, OllamaProvider
    from forest_atlas.cli import run
"""

from .strategy import ForestAtlasSynthesis
from .builder import ForestBuilder
from .models import AtlasForest, AtlasTree, AtlasTreeNode, PrunedForest
from .provider import OllamaProvider, MockModelProvider, ModelProvider
from .graph_types import EnrichedSegment, EdgeType, EDGE_TYPE_PRIORITY

__all__ = [
    "ForestAtlasSynthesis",
    "ForestBuilder",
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
