#!/usr/bin/env python3
"""
Self-contained document segmenter for Forest Atlas.
Splits on markdown headers, code blocks, and paragraph boundaries.
Adds cross-segment IDF-similarity edges so the graph has real topology
(not just a linear chain).
"""

import math
import re
import logging
from collections import Counter
from typing import Dict, List, Set, Tuple

import networkx as nx

from .graph_types import EdgeType, EnrichedSegment

logger = logging.getLogger(__name__)


def segment_and_build_graph(
    text: str,
    min_segment_size: int = 200,
    similarity_threshold: float = 0.15,
    max_cross_edges_per_node: int = 5,
) -> Tuple[Dict[str, EnrichedSegment], nx.DiGraph]:
    """
    Segment text and build a graph with proximity + semantic edges.

    Proximity edges connect consecutive segments (CONTINUES).
    Semantic edges connect non-adjacent segments that share rare terms
    (REFERENCES), weighted by IDF-cosine similarity. This gives the
    graph real topology for forest construction.

    Args:
        similarity_threshold: minimum IDF-cosine similarity for cross-edges
        max_cross_edges_per_node: cap on semantic edges per segment
    """
    raw_parts = _split_text(text)

    # Merge tiny prose segments with their predecessor.
    # Never merge code blocks -- they're atomic.
    merged: List[str] = []
    for part in raw_parts:
        is_code = part.strip().startswith("```")
        prev_is_code = merged and merged[-1].strip().startswith("```")
        if merged and not is_code and not prev_is_code and len(part.strip()) < min_segment_size:
            merged[-1] += "\n\n" + part
        else:
            merged.append(part)

    # Create EnrichedSegment objects with content-type tags
    segments: Dict[str, EnrichedSegment] = {}
    pos = 0
    for i, content in enumerate(merged):
        content = content.strip()
        if not content:
            continue
        sid = f"seg_{i}"
        # A segment IS a code block if it starts with ``` (isolated by _split_text)
        is_code_block = content.startswith("```")
        has_code = is_code_block or "```" in content
        has_math = "$" in content

        # Tag by what the segment IS, not what it contains
        if is_code_block:
            tag = "CODE"
        elif has_math and not has_code:
            tag = "MATH"
        elif content.lstrip().startswith("#"):
            tag = "HEADER"
        else:
            tag = "KEEP"

        seg = EnrichedSegment(
            id=sid,
            content=content,
            start_pos=pos,
            end_pos=pos + len(content),
            has_code=has_code,
            has_math=has_math,
            tag=tag,
            metadata={"content_type": tag},
        )
        segments[sid] = seg
        pos += len(content)

    if not segments:
        return {}, nx.DiGraph()

    # Enrich CODE/MATH segments with adjacent prose context.
    # The code block content stays verbatim for output, but
    # metadata["context"] carries the surrounding prose for
    # embedding/scoring. This prevents embedding models from
    # treating all code blocks as identical.
    seg_list = list(segments.values())
    _enrich_with_adjacent_context(seg_list)

    # Build graph
    graph = nx.DiGraph()

    for seg in seg_list:
        graph.add_node(seg.id, segment=seg)

    # 1. Proximity edges between consecutive segments
    for i in range(len(seg_list) - 1):
        a, b = seg_list[i], seg_list[i + 1]
        graph.add_edge(
            a.id, b.id,
            edge_type=EdgeType.CONTINUES.value,
            weight=0.5,
        )

    # 2. EXPLAINS edges: text before code blocks explains the code
    for i, seg in enumerate(seg_list):
        if seg.has_code and i > 0 and not seg_list[i - 1].has_code:
            graph.add_edge(
                seg_list[i - 1].id, seg.id,
                edge_type=EdgeType.EXPLAINS.value,
                weight=0.8,
            )

    # 3. Cross-segment IDF-similarity edges (the key addition)
    _add_similarity_edges(
        graph, segments, similarity_threshold, max_cross_edges_per_node
    )

    logger.info(
        f"Segmented into {len(segments)} segments, "
        f"{graph.number_of_edges()} edges "
        f"({sum(1 for _, _, d in graph.edges(data=True) if d.get('edge_type') == EdgeType.REFERENCES.value)} semantic)"
    )
    return segments, graph


def _enrich_with_adjacent_context(seg_list: List[EnrichedSegment]):
    """
    Enrich CODE/MATH segments with surrounding prose context.

    For each code/math block, look at the segments immediately before
    and after in document order. Concatenate their prose into
    metadata["context"] -- this is what gets embedded and scored.
    The actual content stays untouched for output.

    This solves the redundancy detection problem: two code blocks
    implementing different algorithms but using similar syntax
    (class ..., def ..., torch...) will have DIFFERENT context
    strings because the explaining prose is different.
    """
    for i, seg in enumerate(seg_list):
        if seg.tag not in ("CODE", "MATH"):
            # Prose segments use their own content as context
            seg.metadata["context"] = seg.content[:300]
            continue

        parts = []

        # Look backward for prose context
        for j in range(i - 1, max(i - 3, -1), -1):
            prev = seg_list[j]
            if prev.tag in ("KEEP", "HEADER"):
                parts.insert(0, prev.content[:150])
                break

        # First line of the code block itself (class name, function name)
        first_line = seg.content.split("\n")[0].strip("`").strip()
        if first_line:
            parts.append(first_line)

        # Look forward for prose context
        for j in range(i + 1, min(i + 3, len(seg_list))):
            nxt = seg_list[j]
            if nxt.tag in ("KEEP", "HEADER"):
                parts.append(nxt.content[:150])
                break

        seg.metadata["context"] = " ".join(parts) if parts else seg.content[:200]


def _add_similarity_edges(
    graph: nx.DiGraph,
    segments: Dict[str, EnrichedSegment],
    threshold: float,
    max_edges: int,
):
    """
    Add REFERENCES edges between non-adjacent segments that share
    rare terms, weighted by IDF-cosine similarity.

    This breaks the linear chain and gives the graph real topology.
    Two segments discussing "catastrophe manifold" 50 paragraphs apart
    get connected, enabling multi-tree forest construction.
    """
    n = len(segments)
    if n < 3:
        return

    # Compute IDF
    token_sets: Dict[str, Set[str]] = {}
    tf_vectors: Dict[str, Counter] = {}
    seg_freq: Counter = Counter()

    for sid, seg in segments.items():
        words = [w.lower() for w in seg.content.split() if len(w) > 3]
        token_sets[sid] = set(words)
        tf_vectors[sid] = Counter(words)
        for w in set(words):
            seg_freq[w] += 1

    idf = {
        w: math.log((n + 1) / (sf + 1)) + 1.0
        for w, sf in seg_freq.items()
    }

    # Compute TF-IDF vectors (sparse: only store nonzero entries)
    tfidf: Dict[str, Dict[str, float]] = {}
    norms: Dict[str, float] = {}
    for sid, tf in tf_vectors.items():
        vec = {w: count * idf.get(w, 1.0) for w, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) if vec else 1.0
        tfidf[sid] = vec
        norms[sid] = norm

    # Compute cosine similarity for all non-adjacent pairs
    # (skip pairs that already have proximity edges)
    seg_ids = list(segments.keys())
    adjacent = set()
    for u, v in graph.edges():
        adjacent.add((u, v))
        adjacent.add((v, u))

    edge_candidates: Dict[str, List[Tuple[float, str]]] = {sid: [] for sid in seg_ids}

    for i in range(len(seg_ids)):
        si = seg_ids[i]
        vi = tfidf[si]
        ni = norms[si]
        if ni == 0:
            continue
        for j in range(i + 2, len(seg_ids)):  # skip i+1 (already has proximity edge)
            sj = seg_ids[j]
            if (si, sj) in adjacent:
                continue

            # Sparse dot product
            vj = tfidf[sj]
            nj = norms[sj]
            if nj == 0:
                continue

            dot = sum(vi[w] * vj.get(w, 0.0) for w in vi if w in vj)
            sim = dot / (ni * nj)

            if sim >= threshold:
                edge_candidates[si].append((sim, sj))
                edge_candidates[sj].append((sim, si))

    # Add top-k edges per node
    edges_added = 0
    added_pairs: Set[Tuple[str, str]] = set()
    for sid in seg_ids:
        candidates = sorted(edge_candidates[sid], key=lambda x: -x[0])
        count = 0
        for sim, other in candidates:
            if count >= max_edges:
                break
            pair = (min(sid, other), max(sid, other))
            if pair in added_pairs:
                continue
            graph.add_edge(
                sid, other,
                edge_type=EdgeType.REFERENCES.value,
                weight=sim,
            )
            added_pairs.add(pair)
            count += 1
            edges_added += 1

    logger.info(f"Added {edges_added} IDF-similarity cross-edges (threshold={threshold})")


def _split_text(text: str) -> List[str]:
    """
    Split text into parts, isolating code blocks as atomic units.

    Order matters: extract code blocks FIRST (they're atomic), then
    split the remaining prose on headers and paragraphs.
    """
    # Step 1: Extract code blocks as atomic units
    # Match ```...``` blocks (possibly with language tag)
    code_pattern = re.compile(r'(```[^\n]*\n[\s\S]*?```)', re.MULTILINE)

    parts: List[str] = []
    last_end = 0
    for match in code_pattern.finditer(text):
        # Prose before this code block
        before = text[last_end:match.start()]
        if before.strip():
            parts.append(("PROSE", before))
        # The code block itself -- atomic, never split further
        parts.append(("CODE", match.group(0)))
        last_end = match.end()

    # Trailing prose
    trailing = text[last_end:]
    if trailing.strip():
        parts.append(("PROSE", trailing))

    # Step 2: Split prose parts on headers and paragraphs
    final: List[str] = []
    for kind, content in parts:
        if kind == "CODE":
            final.append(content)
        else:
            # Split on markdown headers
            header_parts = re.split(r'\n(?=#{1,6}\s)', content)
            for hp in header_parts:
                # Further split large parts on double newlines
                if len(hp) > 3000:
                    sub = re.split(r'\n\n+', hp)
                    final.extend(s for s in sub if s.strip())
                else:
                    if hp.strip():
                        final.append(hp)

    return [p for p in final if p.strip()]
