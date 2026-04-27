#!/usr/bin/env python3
"""
Simple self-contained document segmenter for Forest Atlas.
No dependency on the parent project's segmentation pipeline.
Splits on markdown headers, code blocks, and paragraph boundaries.
"""

import re
import uuid
import logging
from typing import Dict, Tuple

import networkx as nx

from .graph_types import EdgeType, EnrichedSegment

logger = logging.getLogger(__name__)


def segment_and_build_graph(
    text: str,
    min_segment_size: int = 200,
) -> Tuple[Dict[str, EnrichedSegment], nx.DiGraph]:
    """
    Segment text and build a graph with edges.

    Returns:
        (segments dict, networkx DiGraph with edges)
    """
    raw_parts = _split_text(text)

    # Merge tiny segments with their predecessor
    merged = []
    for part in raw_parts:
        if merged and len(part.strip()) < min_segment_size:
            merged[-1] += "\n\n" + part
        else:
            merged.append(part)

    # Create EnrichedSegment objects
    segments: Dict[str, EnrichedSegment] = {}
    pos = 0
    for i, content in enumerate(merged):
        content = content.strip()
        if not content:
            continue
        sid = f"seg_{i}_{uuid.uuid4().hex[:6]}"
        seg = EnrichedSegment(
            id=sid,
            content=content,
            start_pos=pos,
            end_pos=pos + len(content),
            has_code="```" in content,
            has_math="$" in content,
            tag="KEEP",
        )
        segments[sid] = seg
        pos += len(content)

    if not segments:
        return {}, nx.DiGraph()

    # Build graph
    graph = nx.DiGraph()
    seg_list = list(segments.values())

    for seg in seg_list:
        graph.add_node(seg.id, segment=seg)

    # Add proximity edges between consecutive segments
    for i in range(len(seg_list) - 1):
        a, b = seg_list[i], seg_list[i + 1]
        graph.add_edge(
            a.id, b.id,
            edge_type=EdgeType.CONTINUES.value,
            weight=0.6,
        )

    # Add EXPLAINS edges: text before code blocks explains the code
    for i, seg in enumerate(seg_list):
        if seg.has_code and i > 0 and not seg_list[i - 1].has_code:
            graph.add_edge(
                seg_list[i - 1].id, seg.id,
                edge_type=EdgeType.EXPLAINS.value,
                weight=0.8,
            )

    logger.info(f"Segmented into {len(segments)} segments, {graph.number_of_edges()} edges")
    return segments, graph


def _split_text(text: str):
    """Split text on headers and double newlines."""
    # First split on markdown headers
    parts = re.split(r'\n(?=#{1,6}\s)', text)

    # Further split large parts on double newlines
    result = []
    for part in parts:
        if len(part) > 3000:
            sub = re.split(r'\n\n+', part)
            result.extend(sub)
        else:
            result.append(part)

    # Split on code blocks
    final = []
    for part in result:
        if '```' in part:
            pieces = re.split(r'(```[\s\S]*?```)', part)
            final.extend(p for p in pieces if p.strip())
        else:
            final.append(part)

    return [p for p in final if p.strip()]
