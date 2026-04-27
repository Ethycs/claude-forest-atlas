#!/usr/bin/env python3
"""
Cross-encoder reranker that replaces most of the pipeline.

One model (ms-marco-MiniLM, 22M params, 80MB) handles:
  - Importance scoring: score(segment, "key concepts")
  - Redundancy detection: score(seg_A, seg_B) -- high = redundant
  - Topic clustering: pairwise scores -> similarity matrix -> cluster
  - Assembly ordering: score(segment, topic_label) descending
"""

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .graph_types import EnrichedSegment

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _embeddable_text(seg: EnrichedSegment, max_len: int = 512) -> str:
    """
    Return the text to use for embedding/scoring a segment.

    For CODE/MATH: use metadata["context"] (adjacent prose + first line)
    so that similar-looking code blocks with different purposes get
    different embeddings.

    For prose: use the content directly.
    """
    if seg.tag in ("CODE", "MATH"):
        ctx = seg.metadata.get("context", "")
        if ctx:
            return ctx[:max_len]
    return seg.content[:max_len]


CLUSTER_MODEL = "all-MiniLM-L6-v2"  # 80MB bi-encoder for fast clustering


class RerankerPipeline:
    """
    Document indexing and assembly using two small models:
      - Bi-encoder (MiniLM, 80MB): fast embeddings for clustering
      - Cross-encoder (MS MARCO, 80MB): accurate scoring for importance,
        redundancy, and within-topic ordering

    Produces a topically organized, semantically ordered document
    without any LLM calls.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cluster_model: str = CLUSTER_MODEL,
        device: str = "cpu",
    ):
        from sentence_transformers import CrossEncoder, SentenceTransformer
        logger.info(f"Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name, device=device)
        logger.info(f"Loading bi-encoder for clustering: {cluster_model}")
        self.embedder = SentenceTransformer(cluster_model, device=device)
        self._max_len = 512

    # -- 1. Importance scoring --

    def score_importance(
        self,
        segments: Dict[str, EnrichedSegment],
        query: str = "What are the most important technical concepts, algorithms, and implementations?",
    ) -> Dict[str, float]:
        """
        Score each segment's relevance to a global importance query.
        This IS the information content: how much does this segment
        contribute to understanding the document?
        """
        pairs = [
            (query, _embeddable_text(seg, self._max_len))
            for seg in segments.values()
        ]
        scores = self.model.predict(pairs, show_progress_bar=False)

        importance = {}
        for (sid, seg), score in zip(segments.items(), scores):
            importance[sid] = float(score)

        # Normalize to [0, 1]
        vals = list(importance.values())
        mn, mx = min(vals), max(vals)
        if mx > mn:
            importance = {k: (v - mn) / (mx - mn) for k, v in importance.items()}

        return importance

    # -- 2. Pairwise similarity (for clustering + redundancy) --

    def pairwise_scores(
        self,
        segments: Dict[str, EnrichedSegment],
        candidate_pairs: Optional[List[Tuple[str, str]]] = None,
    ) -> Dict[Tuple[str, str], float]:
        """
        Score pairs of segments for similarity.
        High score = semantically similar (potential redundancy or same topic).

        If candidate_pairs is None, scores all pairs (O(n^2)).
        For large n, pass pre-filtered candidates.
        """
        sids = list(segments.keys())

        if candidate_pairs is None:
            # All pairs -- feasible for n < ~500
            pairs_to_score = []
            pair_keys = []
            for i in range(len(sids)):
                for j in range(i + 1, len(sids)):
                    pairs_to_score.append((
                        segments[sids[i]].content[:self._max_len],
                        segments[sids[j]].content[:self._max_len],
                    ))
                    pair_keys.append((sids[i], sids[j]))
        else:
            pairs_to_score = [
                (segments[a].content[:self._max_len], segments[b].content[:self._max_len])
                for a, b in candidate_pairs
                if a in segments and b in segments
            ]
            pair_keys = [p for p in candidate_pairs if p[0] in segments and p[1] in segments]

        if not pairs_to_score:
            return {}

        # Batch score
        scores = self.model.predict(pairs_to_score, show_progress_bar=len(pairs_to_score) > 1000)
        return {key: float(s) for key, s in zip(pair_keys, scores)}

    # -- 3. Topic clustering via bi-encoder embeddings --

    def cluster_segments(
        self,
        segments: Dict[str, EnrichedSegment],
        n_clusters: int = 5,
    ) -> List[List[str]]:
        """
        Cluster segments using bi-encoder embeddings + k-means.

        Uses the fast MiniLM bi-encoder (not the cross-encoder) because:
        1. Embeddings give a proper metric space (cosine distance)
        2. O(n) encoding vs O(n^2) pairwise cross-encoder
        3. K-means works well in embedding space
        """
        sids = list(segments.keys())
        texts = [_embeddable_text(segments[sid], self._max_len) for sid in sids]

        # Encode using context-enriched text
        embeddings = self.embedder.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            batch_size=64, show_progress_bar=False,
        )

        # K-means clustering in embedding space
        labels = self._kmeans(embeddings, n_clusters, max_iter=20)

        # Group by cluster
        clusters: Dict[int, List[str]] = defaultdict(list)
        for sid, label in zip(sids, labels):
            clusters[label].append(sid)

        result = [members for members in clusters.values() if members]
        logger.info(
            f"Clustered {len(sids)} segments into {len(result)} topics "
            f"(sizes: {[len(c) for c in result]})"
        )
        return result

    def _kmeans(self, embeddings: np.ndarray, k: int, max_iter: int = 20):
        """Simple k-means on normalized embeddings (cosine distance)."""
        n = len(embeddings)
        if n <= k:
            return list(range(n))

        # Initialize centroids via k-means++
        centroids = [embeddings[np.random.randint(n)]]
        for _ in range(k - 1):
            dists = np.array([
                min(1.0 - float(np.dot(e, c)) for c in centroids)
                for e in embeddings
            ])
            dists = np.maximum(dists, 0.0)  # clamp numerical negatives
            total = dists.sum()
            if total <= 0:
                idx = np.random.randint(n)
            else:
                probs = dists / total
                idx = np.random.choice(n, p=probs)
            centroids.append(embeddings[idx])
        centroids = np.array(centroids)

        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            # Assign to nearest centroid
            sims = np.dot(embeddings, centroids.T)
            new_labels = np.argmax(sims, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels

            # Update centroids
            for j in range(k):
                members = embeddings[labels == j]
                if len(members) > 0:
                    centroid = members.mean(axis=0)
                    norm = np.linalg.norm(centroid)
                    if norm > 0:
                        centroids[j] = centroid / norm

        return labels.tolist()

    # -- 4. Redundancy detection --

    def find_redundant(
        self,
        segments: Dict[str, EnrichedSegment],
        importance: Dict[str, float],
        pair_scores: Dict[Tuple[str, str], float],
        threshold: float = 0.8,
    ) -> Set[str]:
        """
        Find redundant segments: if two segments have high pairwise
        score, drop the one with lower importance.
        """
        redundant = set()
        # Normalize pair scores to [0,1]
        vals = list(pair_scores.values())
        if not vals:
            return redundant
        mn, mx = min(vals), max(vals)
        rng = mx - mn if mx > mn else 1.0

        for (a, b), score in pair_scores.items():
            norm_score = (score - mn) / rng
            if norm_score >= threshold:
                # Drop the less important one
                if importance.get(a, 0) < importance.get(b, 0):
                    redundant.add(a)
                else:
                    redundant.add(b)

        return redundant

    # -- 5. Full pipeline: index + assemble --

    def index_and_assemble(
        self,
        segments: Dict[str, EnrichedSegment],
        n_topics: int = 5,
        redundancy_threshold: float = 0.8,
        importance_query: str = "What are the most important technical concepts, algorithms, and implementations?",
    ) -> str:
        """
        Full pipeline: importance -> redundancy -> clustering -> assembly.

        Uses bi-encoder (MiniLM) for clustering + redundancy detection,
        cross-encoder (MS MARCO) for importance scoring + within-topic ordering.
        Zero LLM calls.
        """
        logger.info(f"Reranker pipeline: {len(segments)} segments, {n_topics} topics")

        # Step 1: importance scoring (cross-encoder, accurate)
        logger.info("Step 1: scoring importance")
        importance = self.score_importance(segments, importance_query)

        # Step 2: embed all segments (bi-encoder, using context for CODE/MATH)
        logger.info("Step 2: embedding for clustering + redundancy")
        sids = list(segments.keys())
        texts = [_embeddable_text(segments[sid], self._max_len) for sid in sids]
        embeddings = self.embedder.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            batch_size=64, show_progress_bar=False,
        )
        sid_to_emb = {sid: emb for sid, emb in zip(sids, embeddings)}

        # Step 3: redundancy removal (cosine similarity on embeddings)
        logger.info("Step 3: removing redundancy")
        redundant = self._find_redundant_by_embedding(
            segments, importance, sid_to_emb, threshold=redundancy_threshold
        )
        active_segs = {sid: seg for sid, seg in segments.items() if sid not in redundant}
        logger.info(f"Removed {len(redundant)} redundant, {len(active_segs)} remaining")

        # Step 4: cluster (bi-encoder k-means)
        logger.info("Step 4: clustering into topics")
        clusters = self.cluster_segments(active_segs, n_topics)

        # Step 5: within each cluster, rerank by cross-encoder
        logger.info("Step 5: ordering within topics")
        parts = [f"# Document ({len(clusters)} topics)\n"]

        for i, cluster_sids in enumerate(clusters):
            # Pick best label: prefer HEADER/KEEP over CODE
            label_candidates = sorted(
                cluster_sids,
                key=lambda s: (
                    0 if getattr(segments.get(s), 'tag', '') == 'HEADER' else
                    1 if getattr(segments.get(s), 'tag', '') == 'KEEP' else 2,
                    -importance.get(s, 0),
                ),
            )
            best_sid = label_candidates[0]
            best_seg = segments[best_sid]
            label = best_seg.content[:120].replace("\n", " ").strip()
            # Strip markdown/code artifacts from label
            label = label.lstrip("#").lstrip("`").strip()
            if label.startswith("python"):
                label = label[6:].strip()

            # Cross-encoder rerank within topic (using context for CODE)
            cluster_segs = {sid: segments[sid] for sid in cluster_sids if sid in segments}
            if len(cluster_segs) > 1:
                pairs = [
                    (label, _embeddable_text(seg, self._max_len))
                    for seg in cluster_segs.values()
                ]
                scores = self.model.predict(pairs, show_progress_bar=False)
                ranked = sorted(zip(cluster_sids, scores), key=lambda x: -x[1])
            else:
                ranked = [(sid, 1.0) for sid in cluster_sids]

            parts.append(f"\n## Topic {i + 1}: {label[:80]}")
            parts.append(f"*{len(ranked)} segments*\n")

            for sid, _score in ranked:
                seg = segments[sid]
                parts.append(seg.content)

            parts.append("\n---")

        return "\n\n".join(parts)

    def _find_redundant_by_embedding(
        self,
        segments: Dict[str, EnrichedSegment],
        importance: Dict[str, float],
        sid_to_emb: Dict[str, np.ndarray],
        threshold: float = 0.85,
    ) -> Set[str]:
        """
        Find redundant segments via embedding cosine similarity.
        Faster than pairwise cross-encoder: O(n^2) dot products
        on precomputed embeddings instead of O(n^2) model calls.
        """
        redundant = set()
        sids = sorted(importance, key=importance.get, reverse=True)

        for i, sid_a in enumerate(sids):
            if sid_a in redundant:
                continue
            emb_a = sid_to_emb.get(sid_a)
            if emb_a is None:
                continue
            for sid_b in sids[i + 1:]:
                if sid_b in redundant:
                    continue
                emb_b = sid_to_emb.get(sid_b)
                if emb_b is None:
                    continue
                sim = float(np.dot(emb_a, emb_b))
                if sim >= threshold:
                    # Drop the less important one (sid_b, since sorted desc)
                    redundant.add(sid_b)

        return redundant
