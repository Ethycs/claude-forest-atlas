#!/usr/bin/env python3
"""
Vendored graph types for standalone Forest Atlas.
Extracted from layered-context-graph/src/graph/graph_objects.py.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum


@dataclass
class EnrichedSegment:
    """A structured data class for a document segment."""
    id: str
    content: str
    start_pos: int
    end_pos: int
    has_math: bool = False
    has_code: bool = False
    tag: str = "track"
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class EdgeType(Enum):
    """Types of relationships between segments."""
    NO_RELATION = 0
    EXPLAINS = 1
    ELABORATES = 2
    CONTRADICTS = 3
    IS_EXAMPLE_OF = 4
    IS_CONSEQUENCE_OF = 5
    DEPENDS_ON = 6
    SUMMARIZES = 7
    REFERENCES = 8
    CONTINUES = 9


EDGE_TYPE_PRIORITY = {
    EdgeType.DEPENDS_ON: 100,
    EdgeType.IS_CONSEQUENCE_OF: 90,
    EdgeType.EXPLAINS: 80,
    EdgeType.ELABORATES: 70,
    EdgeType.IS_EXAMPLE_OF: 60,
    EdgeType.CONTINUES: 50,
    EdgeType.SUMMARIZES: 40,
    EdgeType.REFERENCES: 30,
    EdgeType.CONTRADICTS: 20,
    EdgeType.NO_RELATION: 10,
}


@dataclass
class DualLevelEdge:
    """Edge with both token and node-level attention information."""
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float
    token_level_attention: float = 0.0
    node_level_attention: float = 0.0
    cross_level_agreement: float = 0.0

    @property
    def combined_strength(self) -> float:
        return (self.weight + self.token_level_attention + self.node_level_attention) / 3.0
