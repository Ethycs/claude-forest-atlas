#!/usr/bin/env python3
"""
Forest Atlas Synthesis Strategy
================================
Multi-tree importance-ordered document synthesis with leaf pruning
and skeleton-first prompting.

Synthesis proceeds in tiers:
  1. Skeleton pass: roots only -> document outline
  2. Tier-1 expansion: root + direct children per tree -> sections
  3. Tier-2+ expansion: deeper subtrees as elaborations
  4. Final assembly: combine sections with skeleton as scaffold
"""

import logging
from typing import Any, Dict, List, Optional, Protocol, Tuple

import networkx as nx

from .graph_types import EdgeType, EnrichedSegment
from .provider import ModelProvider
from .builder import ForestBuilder
from .models import AtlasForest, AtlasTree, AtlasTreeNode, PrunedForest

logger = logging.getLogger(__name__)

_PREVIEW_LEN = 800


class PartitionManager(Protocol):
    """Minimal interface for partition managers (standalone or parent project)."""
    segments: Dict[str, EnrichedSegment]
    graph: nx.DiGraph


class ForestAtlasSynthesis:
    """
    Forest Atlas synthesis strategy.

    Builds importance-ordered trees from the enriched graph, optionally
    prunes by threshold, and synthesizes documents using skeleton-first
    prompting.
    """

    def __init__(self):
        self.description = (
            "Forest Atlas: multi-tree importance-ordered synthesis "
            "with leaf pruning and skeleton-first prompting"
        )

    def get_strategy_name(self) -> str:
        return "forest_atlas"

    def generate_document(
        self,
        manager: PartitionManager,
        strategy_params: Dict[str, Any],
    ) -> str:
        model_provider = strategy_params.get('_model_provider')
        if not model_provider:
            raise ValueError("ForestAtlasSynthesis requires '_model_provider' in strategy_params")

        tau = strategy_params.get('tau', 0.0)
        max_trees = strategy_params.get('max_trees', 10)
        min_root_importance = strategy_params.get('min_root_importance', 0.3)
        document_style = strategy_params.get('document_style', 'technical')
        skeleton_only = strategy_params.get('skeleton_only', False)
        max_tokens = strategy_params.get('max_tokens_per_section', 500)

        logger.info(
            f"ForestAtlas: starting (tau={tau}, max_trees={max_trees}, "
            f"style={document_style}, skeleton_only={skeleton_only})"
        )

        nx_graph, segments = self._prepare_graph(manager)

        if not segments:
            return "No content available for synthesis."
        if len(segments) <= 2:
            return self._simple_output(segments, model_provider, document_style)

        builder = ForestBuilder()
        forest = builder.build_forest(nx_graph, segments, max_trees, min_root_importance)

        if tau > 0:
            pruned = builder.prune_forest(forest, tau, source_graph=nx_graph)
            forest = pruned.forest
            logger.info(f"ForestAtlas: pruned {len(pruned.pruned_node_ids)} nodes at tau={tau}")

        if not forest.trees:
            return "Forest construction produced no trees."

        skeleton = self._build_skeleton(forest, segments, model_provider, document_style)

        if skeleton_only:
            return skeleton

        sections = self._expand_trees(forest, segments, model_provider, document_style, skeleton, max_tokens)

        if len(sections) == 1:
            return sections[0]

        return self._assemble_document(sections, skeleton, model_provider, document_style, max_tokens)

    def _prepare_graph(self, manager) -> Tuple[nx.DiGraph, Dict[str, EnrichedSegment]]:
        nx_graph = nx.DiGraph()
        segments: Dict[str, EnrichedSegment] = {}

        for seg_id, segment in manager.segments.items():
            if getattr(segment, 'tag', 'KEEP') == 'KEEP':
                nx_graph.add_node(seg_id)
                segments[seg_id] = segment

        source_graph = getattr(manager, 'enriched_graph', None) or getattr(manager, 'graph', None)
        if source_graph is not None:
            for u, v, data in source_graph.edges(data=True):
                if u in segments and v in segments:
                    nx_graph.add_edge(u, v, **data)

        logger.info(f"ForestAtlas: {len(segments)} segments, {nx_graph.number_of_edges()} edges")
        return nx_graph, segments

    def _build_skeleton(self, forest, segments, model_provider, style):
        root_previews = []
        for i, tree in enumerate(forest.trees):
            seg = segments.get(tree.root.segment_id)
            if not seg:
                continue
            root_previews.append(
                f"Section {i+1} (importance: {tree.root_importance:.2f}, "
                f"{len(tree.root.children)} subtopics):\n{seg.content[:_PREVIEW_LEN]}"
            )

        prompt = (
            f"You are organizing a document from its most important sections.\n"
            f"Below are the core topics, ordered by importance. "
            f"Create a document skeleton that outlines how these sections connect.\n\n"
            f"{chr(10).join(root_previews)}\n\n"
            f"Style: {_STYLE_INSTRUCTIONS.get(style, _STYLE_INSTRUCTIONS['technical'])}\n\n"
            f"Write the document skeleton:"
        )

        try:
            return model_provider.generate(prompt, max_tokens=600)
        except Exception as e:
            logger.error(f"ForestAtlas: skeleton failed: {e}")
            return "\n\n".join(
                f"## Section {i+1}\n{segments[t.root.segment_id].content[:300]}"
                for i, t in enumerate(forest.trees) if t.root.segment_id in segments
            )

    def _expand_trees(self, forest, segments, model_provider, style, skeleton, max_tokens):
        sections = []
        for tree in forest.trees:
            root_seg = segments.get(tree.root.segment_id)
            if not root_seg:
                continue
            tier1 = self._build_tier_prompt(tree.root, segments, skeleton, style)
            try:
                section = model_provider.generate(tier1, max_tokens=max_tokens)
            except Exception as e:
                logger.error(f"ForestAtlas: tier-1 failed for tree {tree.tree_id}: {e}")
                section = root_seg.content[:_PREVIEW_LEN]

            for child in tree.root.children:
                if child.children:
                    sub = self._expand_subtree(child, segments, section, style, model_provider, max_tokens)
                    if sub:
                        section += "\n\n" + sub
            sections.append(section)
        return sections

    def _expand_subtree(self, node, segments, parent_context, style, model_provider, max_tokens):
        seg = segments.get(node.segment_id)
        if not seg:
            return ""
        child_parts = []
        for child in node.children:
            cs = segments.get(child.segment_id)
            if not cs:
                continue
            rel = child.edge_type_to_parent.name if child.edge_type_to_parent else "RELATED_TO"
            child_parts.append(f"[{rel}] {cs.content[:400]}")
        if not child_parts:
            return ""
        prompt = (
            f"Expand on this topic with the supporting details below.\n\n"
            f"Topic:\n{seg.content[:500]}\n\n"
            f"Supporting details:\n{chr(10).join(child_parts)}\n\n"
            f"Parent context:\n{parent_context[-300:]}\n\n"
            f"Style: {_STYLE_INSTRUCTIONS.get(style, 'technical')}\n\nWrite the expansion:"
        )
        try:
            return model_provider.generate(prompt, max_tokens=max_tokens)
        except Exception:
            return ""

    def _assemble_document(self, sections, skeleton, model_provider, style, max_tokens):
        if len(sections) > 5:
            return self._hierarchical_reduce(sections, model_provider, style, max_tokens)
        sections_text = "\n\n---\n\n".join(f"Section {i+1}:\n{s[:600]}" for i, s in enumerate(sections))
        prompt = (
            f"Assemble these sections into a single coherent document.\n"
            f"Document skeleton:\n{skeleton[:500]}\n\n"
            f"Sections:\n{sections_text}\n\n"
            f"Style: {_STYLE_INSTRUCTIONS.get(style, 'technical')}\n\nWrite the final document:"
        )
        try:
            return model_provider.generate(prompt, max_tokens=max_tokens * 3)
        except Exception:
            return "\n\n".join(sections)

    def _hierarchical_reduce(self, sections, model_provider, style, max_tokens, chunk_size=4):
        current = sections
        for level in range(8):
            if len(current) <= 1:
                break
            nxt = []
            for i in range(0, len(current), chunk_size):
                chunk = current[i:i+chunk_size]
                if len(chunk) == 1:
                    nxt.append(chunk[0])
                    continue
                combined = "\n\n".join(f"Part {j+1}:\n{s[:500]}" for j, s in enumerate(chunk))
                prompt = f"Synthesize these {len(chunk)} parts.\nStyle: {_STYLE_INSTRUCTIONS.get(style, 'technical')}\n\n{combined}\n\nWrite:"
                try:
                    nxt.append(model_provider.generate(prompt, max_tokens=max_tokens))
                except Exception:
                    nxt.append("\n\n".join(chunk))
            current = nxt
        return current[0] if current else ""

    def _simple_output(self, segments, model_provider, style):
        contents = [seg.content for seg in segments.values()]
        return contents[0] if len(contents) == 1 else "\n\n".join(contents)

    def _build_tier_prompt(self, root, segments, skeleton, style):
        root_seg = segments.get(root.segment_id)
        if not root_seg:
            return ""
        child_parts = []
        for child in root.children:
            cs = segments.get(child.segment_id)
            if not cs:
                continue
            rel = child.edge_type_to_parent.name if child.edge_type_to_parent else "RELATED_TO"
            child_parts.append(f"[{rel}] {cs.content[:500]}")
        children_block = ""
        if child_parts:
            children_block = "\n\nSubtopics:\n" + "\n".join(child_parts)
        return (
            f"Write a section for this document.\n\nDocument outline:\n{skeleton[:400]}\n\n"
            f"Main topic (importance: {root.importance:.2f}):\n{root_seg.content[:_PREVIEW_LEN]}"
            f"{children_block}\n\nStyle: {_STYLE_INSTRUCTIONS.get(style, 'technical')}\n\nWrite the section:"
        )


_STYLE_INSTRUCTIONS = {
    'technical': "Create a detailed technical section. Preserve ALL code examples, formulas, and implementation specifics.",
    'narrative': "Create a flowing narrative. Emphasize the 'why' and conceptual journey.",
    'loose_threads': "Focus on unexplored ideas, alternative approaches, and open questions.",
    'unified': "Balanced section preserving technical details with clear narrative flow.",
    'combined': "Comprehensive section: technical details, conceptual story, unexplored areas. Label as [TECHNICAL], [NARRATIVE], [LOOSE THREAD].",
}
