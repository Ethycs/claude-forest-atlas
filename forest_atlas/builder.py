#!/usr/bin/env python3
"""
Forest Builder
==============
Algorithms for constructing, pruning, and multi-resolution projection of
importance-ordered tree forests from enriched segment graphs.

Tree construction uses a greedy max-weight spanning approach:
  1. Score all nodes via global importance (PageRank + edge-type)
  2. Select diverse high-importance roots
  3. Grow each tree outward via Prim's max-spanning
  4. Prune leaves iteratively below threshold tau
  5. Compress bridges, redistribute importance, adopt small trees
"""

import heapq
import logging
import math
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from .graph_types import EDGE_TYPE_PRIORITY, EdgeType, EnrichedSegment
from .importance import ImportanceCalculator
from .models import AtlasForest, AtlasTree, AtlasTreeNode, PrunedForest

logger = logging.getLogger(__name__)


class ForestBuilder:
    """Builds importance-ordered forests from enriched segment graphs."""

    def __init__(self, importance_calculator: Optional[ImportanceCalculator] = None):
        self.importance_calculator = importance_calculator or ImportanceCalculator()

    def build_forest(
        self,
        graph: nx.DiGraph,
        segments: Dict[str, EnrichedSegment],
        max_trees: int = 10,
        min_root_importance: float = 0.3,
        importance_override: Optional[Dict[str, float]] = None,
    ) -> AtlasForest:
        """
        Extract a maximum spanning forest from the enriched graph.

        Args:
            importance_override: If provided, use these scores instead of
                computing from graph metrics.
        """
        if not segments:
            return AtlasForest()

        if importance_override is not None:
            importance = dict(importance_override)
        else:
            importance = self.importance_calculator.calculate_global_importance(graph, segments)

        max_imp = max(importance.values()) if importance else 1.0
        if max_imp > 0:
            importance = {k: v / max_imp for k, v in importance.items()}

        importance = self._redundancy_discount(importance, segments, graph)

        roots = self._select_roots(graph, importance, max_trees, min_root_importance)
        if not roots:
            best = max(importance, key=importance.get)
            roots = [best]

        logger.info(f"Forest: selected {len(roots)} roots from {len(segments)} segments")

        assigned: Set[str] = set()
        node_to_tree: Dict[str, int] = {}
        undirected = graph.to_undirected(as_view=True)

        # Initialize all trees simultaneously with their roots
        tree_data: List[dict] = []
        for tree_id, root_id in enumerate(roots):
            if root_id in assigned:
                continue
            root_node = AtlasTreeNode(
                segment_id=root_id,
                importance=importance.get(root_id, 0.0),
                depth=0,
            )
            assigned.add(root_id)
            node_to_tree[root_id] = tree_id
            node_map = {root_id: root_node}
            frontier: List[Tuple[float, str, str, Optional[EdgeType]]] = []
            self._push_neighbors(graph, undirected, root_id, importance, assigned, frontier)
            tree_data.append({
                "tree_id": tree_id,
                "root": root_node,
                "node_map": node_map,
                "frontier": frontier,
            })

        # Round-robin Prim's: each tree claims one node per round.
        # This prevents the first tree from absorbing everything in
        # a connected graph. Each root grows outward at the same rate.
        active = True
        while active:
            active = False
            for td in tree_data:
                frontier = td["frontier"]
                node_map = td["node_map"]
                tree_id = td["tree_id"]

                # Try to claim one node for this tree
                claimed = False
                while frontier and not claimed:
                    neg_weight, child_id, parent_id, edge_type = heapq.heappop(frontier)
                    if child_id in assigned:
                        continue

                    parent_node = node_map[parent_id]
                    child_node = AtlasTreeNode(
                        segment_id=child_id,
                        importance=importance.get(child_id, 0.0),
                        depth=parent_node.depth + 1,
                        edge_type_to_parent=edge_type,
                    )
                    parent_node.children.append(child_node)
                    node_map[child_id] = child_node
                    assigned.add(child_id)
                    node_to_tree[child_id] = tree_id
                    self._push_neighbors(graph, undirected, child_id, importance, assigned, frontier)
                    claimed = True
                    active = True

        trees = []
        for td in tree_data:
            tree = AtlasTree(
                root=td["root"], tree_id=td["tree_id"],
                root_importance=importance.get(td["root"].segment_id, 0.0),
            )
            tree.recompute_metadata()
            trees.append(tree)

        orphans = [sid for sid in segments if sid not in assigned]
        if orphans:
            logger.info(f"Forest: {len(orphans)} orphan nodes")

        forest = AtlasForest(
            trees=sorted(trees, key=lambda t: t.root_importance, reverse=True),
            orphan_nodes=orphans,
            node_to_tree=node_to_tree,
            importance_scores=importance,
        )
        logger.info(f"Forest: {len(trees)} trees, {sum(t.node_count for t in trees)} nodes, {len(orphans)} orphans")
        return forest

    def prune_forest(
        self,
        forest: AtlasForest,
        tau: float,
        source_graph: Optional[nx.DiGraph] = None,
    ) -> PrunedForest:
        """4-pass pruning: leaves, bridges, redistribute, adopt."""
        pruned_ids: Set[str] = set()
        compressed_ids: Set[str] = set()
        importance = forest.importance_scores
        tree_taus = self._adaptive_tau(forest, tau)

        changed = True
        while changed:
            changed = False
            for tree in forest.trees:
                t = tree_taus.get(tree.tree_id, tau)
                if self._prune_leaves(tree.root, t, importance, pruned_ids):
                    changed = True

        for tree in forest.trees:
            t = tree_taus.get(tree.tree_id, tau)
            self._compress_bridges(tree.root, t, importance, compressed_ids, source_graph)

        all_removed = pruned_ids | compressed_ids

        if source_graph is not None and all_removed:
            self._redistribute_importance(forest, all_removed, source_graph)
        if source_graph is not None:
            self._adopt_small_trees(forest, source_graph, min_tree_size=2)

        surviving = 0
        live_trees = []
        for tree in forest.trees:
            tree.recompute_metadata()
            if tree.node_count > 0:
                live_trees.append(tree)
                surviving += tree.node_count

        forest.trees = live_trees
        forest.trees.sort(key=lambda t: t.root_importance, reverse=True)
        for pid in all_removed:
            forest.node_to_tree.pop(pid, None)

        result = PrunedForest(
            forest=forest, tau=tau,
            pruned_node_ids=all_removed, surviving_node_count=surviving,
        )
        logger.info(f"Pruned tau={tau}: {len(pruned_ids)} leaves, {len(compressed_ids)} bridges, {surviving} surviving")
        return result

    def multi_resolution(
        self, graph: nx.DiGraph, segments: Dict[str, EnrichedSegment],
        tau_values: List[float], max_trees: int = 10, min_root_importance: float = 0.3,
    ) -> Dict[float, PrunedForest]:
        results: Dict[float, PrunedForest] = {}
        for tau in sorted(tau_values):
            forest = self.build_forest(graph, segments, max_trees, min_root_importance)
            if tau > 0:
                results[tau] = self.prune_forest(forest, tau)
            else:
                results[tau] = PrunedForest(
                    forest=forest, tau=0.0,
                    surviving_node_count=sum(t.node_count for t in forest.trees),
                )
        return results

    # -- Private helpers --

    def _select_roots(self, graph, importance, max_trees, min_root_importance):
        sorted_nodes = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        roots, root_set = [], set()
        for node_id, imp in sorted_nodes:
            if imp < min_root_importance or len(roots) >= max_trees:
                break
            if any(graph.has_edge(node_id, r) or graph.has_edge(r, node_id) for r in root_set):
                continue
            roots.append(node_id)
            root_set.add(node_id)
        return roots

    def _redundancy_discount(self, importance, segments, graph):
        """
        IDF-weighted redundancy discount.

        Instead of raw Jaccard overlap, weights shared terms by their
        inverse segment frequency. A shared rare term (high IDF) causes
        more discount than a shared common term.

        This is the information-theoretically correct discount:
            overlap(s, covered) = sum_{w in s cap covered} IDF(w) / sum_{w in s} IDF(w)

        which measures what fraction of s's INFORMATION (not just tokens)
        is already covered.
        """
        idf, token_sets = self.importance_calculator.compute_idf(segments)

        discounted = dict(importance)
        covered_tokens: Set[str] = set()
        for sid in sorted(importance, key=importance.get, reverse=True):
            tokens = token_sets.get(sid, set())
            if not tokens:
                continue
            overlap = self.importance_calculator.idf_weighted_overlap(
                tokens, covered_tokens, idf
            )
            discounted[sid] = importance[sid] * (1.0 - 0.5 * overlap)
            covered_tokens |= tokens
        return discounted

    def _adaptive_tau(self, forest, base_tau):
        importance = forest.importance_scores
        all_imps = [importance.get(n.segment_id, 0.0) for t in forest.trees for n in t.iter_dfs()]
        if not all_imps:
            return {}
        global_avg = sum(all_imps) / len(all_imps)
        tree_taus = {}
        for tree in forest.trees:
            imps = [importance.get(n.segment_id, 0.0) for n in tree.iter_dfs()]
            avg = sum(imps) / len(imps) if imps else global_avg
            ratio = global_avg / avg if avg > 0 else 1.0
            tree_taus[tree.tree_id] = base_tau * max(0.5, min(2.0, ratio))
        return tree_taus

    def _push_neighbors(self, digraph, undirected, node_id, importance, assigned, frontier):
        for neighbor in undirected.neighbors(node_id):
            if neighbor in assigned:
                continue
            edge_type, edge_weight = self._best_edge(digraph, node_id, neighbor)
            priority = EDGE_TYPE_PRIORITY.get(edge_type, 10)
            combined = priority * edge_weight * (0.1 + importance.get(neighbor, 0.0))
            heapq.heappush(frontier, (-combined, neighbor, node_id, edge_type))

    def _best_edge(self, digraph, u, v):
        best_type, best_weight = EdgeType.NO_RELATION, 0.5
        for src, tgt in [(u, v), (v, u)]:
            if digraph.has_edge(src, tgt):
                data = digraph.edges[src, tgt]
                try:
                    etype = EdgeType(data.get('edge_type', 0))
                except ValueError:
                    etype = EdgeType.NO_RELATION
                weight = data.get('weight', 0.5)
                if EDGE_TYPE_PRIORITY.get(etype, 0) > EDGE_TYPE_PRIORITY.get(best_type, 0):
                    best_type, best_weight = etype, weight
        return best_type, best_weight

    def _prune_leaves(self, node, tau, importance, pruned_ids):
        changed = False
        for child in list(node.children):
            if self._prune_leaves(child, tau, importance, pruned_ids):
                changed = True
        surviving = []
        for child in node.children:
            if child.is_leaf() and importance.get(child.segment_id, 0.0) < tau:
                pruned_ids.add(child.segment_id)
                changed = True
            else:
                surviving.append(child)
        node.children = surviving
        return changed

    def _compress_bridges(self, node, tau, importance, compressed_ids, source_graph=None):
        for child in list(node.children):
            self._compress_bridges(child, tau, importance, compressed_ids, source_graph)
        new_children = []
        for child in node.children:
            if (not child.is_leaf()
                    and importance.get(child.segment_id, 0.0) < tau
                    and not self._has_strong_attention(node, child, source_graph, tau)):
                compressed_ids.add(child.segment_id)
                for gc in child.children:
                    cp = EDGE_TYPE_PRIORITY.get(child.edge_type_to_parent, 10) if child.edge_type_to_parent else 0
                    gp = EDGE_TYPE_PRIORITY.get(gc.edge_type_to_parent, 10) if gc.edge_type_to_parent else 0
                    if cp > gp:
                        gc.edge_type_to_parent = child.edge_type_to_parent
                    gc.depth = child.depth
                    new_children.append(gc)
            else:
                new_children.append(child)
        node.children = new_children

    def _has_strong_attention(self, parent, bridge, source_graph, tau):
        if source_graph is None:
            return False
        ids = [parent.segment_id] + [c.segment_id for c in bridge.children]
        for other_id in ids:
            for u, v in [(bridge.segment_id, other_id), (other_id, bridge.segment_id)]:
                if source_graph.has_edge(u, v):
                    data = source_graph.edges[u, v]
                    dual = data.get('dual_edge')
                    if dual is not None and dual.combined_strength >= tau:
                        return True
                    strength = data.get('confidence', data.get('weight', 0.0))
                    if strength >= tau:
                        return True
        return False

    def _redistribute_importance(self, forest, removed_ids, source_graph):
        importance = forest.importance_scores
        surviving = set(forest.node_to_tree.keys())
        for rid in removed_ids:
            rimp = importance.get(rid, 0.0)
            if rimp <= 0:
                continue
            neighbors = []
            for nb in source_graph.predecessors(rid):
                if nb in surviving:
                    neighbors.append((nb, source_graph.edges[nb, rid].get('weight', 0.5)))
            for nb in source_graph.successors(rid):
                if nb in surviving:
                    neighbors.append((nb, source_graph.edges[rid, nb].get('weight', 0.5)))
            if not neighbors:
                continue
            total_w = sum(w for _, w in neighbors)
            if total_w <= 0:
                continue
            for nid, w in neighbors:
                importance[nid] = importance.get(nid, 0.0) + rimp * (w / total_w)
        for tree in forest.trees:
            tree.root_importance = importance.get(tree.root.segment_id, tree.root_importance)
            tree.root.importance = tree.root_importance

    def _adopt_small_trees(self, forest, source_graph, min_tree_size=2):
        if len(forest.trees) <= 1:
            return
        small = [t for t in forest.trees if t.node_count < min_tree_size]
        large = [t for t in forest.trees if t.node_count >= min_tree_size]
        if not large:
            return
        node_index = {}
        for tree in large:
            for node in tree.iter_dfs():
                node_index[node.segment_id] = (tree, node)
        adopted = set()
        for st in small:
            oid = st.root.segment_id
            best_target, best_w = None, -1.0
            for nb in list(source_graph.predecessors(oid)) + list(source_graph.successors(oid)):
                if nb not in node_index:
                    continue
                w = 0.0
                if source_graph.has_edge(oid, nb):
                    w = max(w, source_graph.edges[oid, nb].get('weight', 0.0))
                if source_graph.has_edge(nb, oid):
                    w = max(w, source_graph.edges[nb, oid].get('weight', 0.0))
                if w > best_w:
                    best_w, best_target = w, nb
            if best_target and best_target in node_index:
                tt, tn = node_index[best_target]
                etype = self._best_edge(source_graph, oid, best_target)[0]
                an = AtlasTreeNode(segment_id=oid, importance=st.root.importance,
                                   children=st.root.children, depth=tn.depth + 1,
                                   edge_type_to_parent=etype)
                tn.children.append(an)
                forest.node_to_tree[oid] = tt.tree_id
                for c in st.root.children:
                    for d in _iter_all(c):
                        forest.node_to_tree[d.segment_id] = tt.tree_id
                adopted.add(st.tree_id)
        if adopted:
            forest.trees = [t for t in forest.trees if t.tree_id not in adopted]


def _iter_all(node):
    yield node
    for child in node.children:
        yield from _iter_all(child)
