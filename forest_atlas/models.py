#!/usr/bin/env python3
"""
Forest Atlas Data Structures
=============================
Core data structures for the multi-tree importance-ordered synthesis approach.

An AtlasForest is an ordered collection of AtlasTrees, each rooted at a
high-importance segment. Leaf pruning at threshold tau removes low-importance
terminal nodes, guaranteeing no low-importance node bridges two important ones.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Set
from collections import deque

from .graph_types import EdgeType


@dataclass
class AtlasTreeNode:
    """A node in an importance tree."""
    segment_id: str
    importance: float
    children: List['AtlasTreeNode'] = field(default_factory=list)
    depth: int = 0
    edge_type_to_parent: Optional[EdgeType] = None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def descendant_count(self) -> int:
        count = 0
        for child in self.children:
            count += 1 + child.descendant_count()
        return count


@dataclass
class AtlasTree:
    """A single tree rooted at a high-importance segment."""
    root: AtlasTreeNode
    tree_id: int
    root_importance: float
    node_count: int = 1
    max_depth: int = 0

    def iter_dfs(self) -> Iterator[AtlasTreeNode]:
        """Depth-first pre-order iteration."""
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            for child in reversed(node.children):
                stack.append(child)

    def iter_bfs_by_depth(self) -> Dict[int, List[AtlasTreeNode]]:
        """Return nodes grouped by depth level."""
        levels: Dict[int, List[AtlasTreeNode]] = {}
        queue = deque([self.root])
        while queue:
            node = queue.popleft()
            levels.setdefault(node.depth, []).append(node)
            for child in node.children:
                queue.append(child)
        return levels

    def recompute_metadata(self):
        """Recompute node_count and max_depth after pruning."""
        count = 0
        max_d = 0
        for node in self.iter_dfs():
            count += 1
            if node.depth > max_d:
                max_d = node.depth
        self.node_count = count
        self.max_depth = max_d


@dataclass
class AtlasForest:
    """An ordered collection of importance trees."""
    trees: List[AtlasTree] = field(default_factory=list)
    orphan_nodes: List[str] = field(default_factory=list)
    node_to_tree: Dict[str, int] = field(default_factory=dict)
    importance_scores: Dict[str, float] = field(default_factory=dict)

    def total_nodes(self) -> int:
        return sum(t.node_count for t in self.trees) + len(self.orphan_nodes)

    def segment_ids(self) -> Set[str]:
        ids = set(self.orphan_nodes)
        for tree in self.trees:
            for node in tree.iter_dfs():
                ids.add(node.segment_id)
        return ids


@dataclass
class PrunedForest:
    """A forest after leaf pruning at a specific threshold."""
    forest: AtlasForest
    tau: float
    pruned_node_ids: Set[str] = field(default_factory=set)
    surviving_node_count: int = 0
