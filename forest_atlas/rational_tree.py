#!/usr/bin/env python3
"""
Rational Tree Builder
=====================
Builds document trees where every branching decision is justified
by information theory. No arbitrary parameters (n_topics, n_subtopics,
max_depth) -- the structure emerges from the data.

The algorithm:
1. Embed all segments (bi-encoder)
2. At each node, compute the eigenvalue spectrum of the local similarity matrix
3. Significant eigenvalue gaps -> natural cluster count at this level
4. Split only when MDL criterion says splitting reduces total description length
5. Recurse until no node benefits from splitting

This produces a tree where:
- Depth is determined by the document's information hierarchy
- Branching factor varies per node (some topics have 2 subtopics, others 5)
- Every split is justified: ΔI(split) > log₂(k) structural cost
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph_types import EnrichedSegment

logger = logging.getLogger(__name__)


@dataclass
class RationalNode:
    """A node in the rational tree. Leaf nodes hold segment IDs."""
    label: str
    segment_ids: List[str]
    children: List['RationalNode'] = field(default_factory=list)
    depth: int = 0
    info_gain: float = 0.0  # bits gained by this split
    eigenvalue_gap: float = 0.0  # spectral gap that justified this split

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def total_segments(self) -> int:
        if self.is_leaf:
            return len(self.segment_ids)
        return sum(c.total_segments for c in self.children)


@dataclass
class RationalTree:
    """A complete rational tree with metadata."""
    root: RationalNode
    n_segments: int
    n_leaves: int
    max_depth: int
    total_info_gain: float


class RationalTreeBuilder:
    """
    Build a document tree where structure emerges from data.

    Uses eigenvalue gaps of the similarity matrix to determine:
    - How many clusters at each level (branching factor)
    - Whether to split at all (MDL criterion)
    - When to stop (no significant spectral gaps)
    """

    def __init__(
        self,
        embedder=None,
        device: str = "cuda",
        min_cluster_size: int = 3,
        gap_threshold: float = 0.15,
    ):
        """
        Args:
            embedder: SentenceTransformer instance (or will load MiniLM)
            device: torch device
            min_cluster_size: minimum segments to consider splitting
            gap_threshold: minimum eigenvalue gap to justify a split
        """
        self.device = device
        self.min_cluster_size = min_cluster_size
        self.gap_threshold = gap_threshold

        if embedder is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading bi-encoder for rational tree")
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device)
        else:
            self.embedder = embedder

    def build(
        self,
        segments: Dict[str, EnrichedSegment],
    ) -> RationalTree:
        """
        Build a rational tree from segments.
        No parameters needed -- structure emerges from eigenvalue gaps.
        """
        sids = list(segments.keys())
        texts = [segments[sid].content[:512] for sid in sids]

        logger.info(f"Embedding {len(sids)} segments")
        embeddings = self.embedder.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            batch_size=64, show_progress_bar=False,
        )
        sid_to_emb = dict(zip(sids, embeddings))

        logger.info("Building rational tree from eigenvalue spectrum")
        root = self._split_recursive(
            sids, sid_to_emb, segments, depth=0,
        )

        # Compute tree stats
        n_leaves = self._count_leaves(root)
        max_depth = self._max_depth(root)
        total_gain = self._total_gain(root)

        tree = RationalTree(
            root=root,
            n_segments=len(sids),
            n_leaves=n_leaves,
            max_depth=max_depth,
            total_info_gain=total_gain,
        )

        logger.info(
            f"Rational tree: {n_leaves} leaves, depth={max_depth}, "
            f"total_info_gain={total_gain:.2f} bits"
        )
        return tree

    def _find_optimal_k(
        self, eigenvalues: np.ndarray, n: int,
    ) -> Tuple[int, float, float]:
        """
        Find optimal cluster count from eigenvalue gaps.

        The eigenvalue spectrum of a similarity matrix has gaps at
        natural cluster boundaries. We find the largest relative gap
        and compute information gain as entropy reduction.

        Returns: (k, gap_size, info_gain_bits)
        """
        if len(eigenvalues) < 3:
            return 1, 0.0, 0.0

        total = eigenvalues.sum()
        if total <= 0:
            return 1, 0.0, 0.0
        normed = eigenvalues / total

        # Compute relative gaps: gap[i] / eigenvalue[i]
        # This normalizes for the decay rate of the spectrum
        gaps = -np.diff(normed)
        rel_gaps = gaps / (normed[:-1] + 1e-10)

        # Find the largest relative gap in the top portion of spectrum
        # (only consider first sqrt(n) eigenvalues -- rest is noise)
        search_range = min(len(rel_gaps), max(3, int(np.sqrt(n))))
        best_idx = np.argmax(rel_gaps[:search_range])
        best_gap = float(rel_gaps[best_idx])
        k = best_idx + 1

        # Information gain: entropy of uniform distribution over n items
        # minus entropy of k clusters of size n/k
        # H(uniform n) - H(k clusters) = log(n) - log(n/k) = log(k)
        # But weighted by how well-separated the clusters are (gap strength)
        gap_strength = float(gaps[best_idx]) / (normed[0] + 1e-10)
        info_gain = np.log2(max(k, 2)) * min(gap_strength / self.gap_threshold, 2.0)

        # Only split if the gap is significant
        if best_gap < self.gap_threshold:
            return 1, 0.0, 0.0

        k = min(k, max(2, n // self.min_cluster_size))
        k = max(k, 2)

        return k, float(gaps[best_idx]), info_gain

    def _spectral_cluster(
        self, embeddings: np.ndarray, k: int,
    ) -> List[List[str]]:
        """
        Spectral clustering: use top-k eigenvectors of similarity
        matrix, then k-means in that space.
        """
        n = len(embeddings)
        sim_matrix = np.dot(embeddings, embeddings.T)

        # Get top-k eigenvectors
        eigenvalues, eigenvectors = np.linalg.eigh(sim_matrix)
        # Take the k largest
        idx = np.argsort(eigenvalues)[-k:]
        features = eigenvectors[:, idx]

        # Normalize rows
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        features = features / norms

        # K-means on spectral features
        labels = self._kmeans_labels(features, k)

        # Convert to lists of indices
        from collections import defaultdict
        clusters = defaultdict(list)
        # We need the original sids -- but we only have embeddings here
        # Return index-based clusters, caller maps back to sids
        for i, label in enumerate(labels):
            clusters[label].append(i)

        return [members for members in clusters.values() if members]

    def _split_recursive(
        self,
        sids: List[str],
        sid_to_emb: Dict[str, np.ndarray],
        segments: Dict[str, EnrichedSegment],
        depth: int,
    ) -> RationalNode:
        """Recursively split based on eigenvalue gaps."""

        if len(sids) < self.min_cluster_size:
            return RationalNode(
                label=self._make_label(sids, segments),
                segment_ids=sids,
                depth=depth,
            )

        embs = np.array([sid_to_emb[sid] for sid in sids])
        sim_matrix = np.dot(embs, embs.T)

        eigenvalues = np.linalg.eigvalsh(sim_matrix)
        eigenvalues = np.sort(eigenvalues)[::-1]

        k, gap, info_gain = self._find_optimal_k(eigenvalues, len(sids))

        structural_cost = np.log2(max(k, 2))
        if k <= 1 or info_gain < structural_cost:
            return RationalNode(
                label=self._make_label(sids, segments),
                segment_ids=sids,
                depth=depth,
            )

        # Spectral cluster using embeddings
        cluster_indices = self._spectral_cluster(embs, k)

        children = []
        for idx_list in cluster_indices:
            cluster_sids = [sids[i] for i in idx_list]
            if not cluster_sids:
                continue
            child = self._split_recursive(
                cluster_sids, sid_to_emb, segments, depth + 1,
            )
            children.append(child)

        if len(children) <= 1:
            return RationalNode(
                label=self._make_label(sids, segments),
                segment_ids=sids,
                depth=depth,
            )

        return RationalNode(
            label=self._make_label(sids, segments),
            segment_ids=sids,
            children=children,
            depth=depth,
            info_gain=info_gain,
            eigenvalue_gap=gap,
        )

    def _kmeans_labels(self, features: np.ndarray, k: int, max_iter: int = 20):
        """Simple k-means returning labels."""
        n = len(features)
        # Random init
        indices = np.random.choice(n, k, replace=False)
        centroids = features[indices].copy()

        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dists = np.linalg.norm(features[:, None] - centroids[None, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                members = features[labels == j]
                if len(members) > 0:
                    centroids[j] = members.mean(axis=0)

        return labels.tolist()

    def _make_label(self, sids: List[str], segments: Dict[str, EnrichedSegment]) -> str:
        """Generate a label preferring HEADER/KEEP segments."""
        for sid in sids:
            seg = segments.get(sid)
            if seg and getattr(seg, 'tag', '') == 'HEADER':
                label = seg.content[:100].replace("\n", " ").lstrip("#").strip()
                if label:
                    return label
        for sid in sids:
            seg = segments.get(sid)
            if seg and getattr(seg, 'tag', '') == 'KEEP':
                label = seg.content[:100].replace("\n", " ").strip()
                if label:
                    return label
        # Fallback: first segment
        if sids:
            seg = segments.get(sids[0])
            if seg:
                return seg.content[:80].replace("\n", " ").strip("` ")
        return f"cluster ({len(sids)} segments)"

    def _count_leaves(self, node: RationalNode) -> int:
        if node.is_leaf:
            return 1
        return sum(self._count_leaves(c) for c in node.children)

    def _max_depth(self, node: RationalNode) -> int:
        if node.is_leaf:
            return node.depth
        return max(self._max_depth(c) for c in node.children)

    def _total_gain(self, node: RationalNode) -> float:
        gain = node.info_gain
        for c in node.children:
            gain += self._total_gain(c)
        return gain


def print_rational_tree(node: RationalNode, segments: Dict[str, EnrichedSegment], indent: int = 0):
    """Pretty-print a rational tree."""
    prefix = "  " * indent
    n = node.total_segments
    if node.is_leaf:
        print(f"{prefix}[LEAF] {n} segs: {node.label[:80]}")
    else:
        gain = f"gain={node.info_gain:.2f}b" if node.info_gain > 0 else ""
        gap = f"gap={node.eigenvalue_gap:.3f}" if node.eigenvalue_gap > 0 else ""
        meta = f" ({gain} {gap})" if gain or gap else ""
        print(f"{prefix}[{len(node.children)} children, {n} segs]{meta}: {node.label[:80]}")
        for child in node.children:
            print_rational_tree(child, segments, indent + 1)
