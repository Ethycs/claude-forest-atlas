#!/usr/bin/env python3
"""
Forest Atlas Synthesis Strategy
================================
Default pipeline (Step 10 + DocOrder):
  1. IDF importance scoring (TF-ISF content 70% + PageRank structural 30%)
  2. IDF-weighted redundancy discount (~63% submodular optimal)
  3. Cross-segment IDF-cosine edges + proximity edges
  4. Round-robin Prim's max-spanning forest
  5. 4-pass pruning (leaves, bridges, redistribution, adoption)
  6. Adaptive tau per tree
  7. Document-order sort within each tree
  8. Optional: LLM synthesis or structure-only output

Alternative modes (opt-in via strategy_params):
  - mode="accumulated": 3-pass topic discovery (Step 11)
  - mode="reranker": bi-encoder clustering + cross-encoder ordering (Step 13)
  - mode="llm": LLM-driven recursive accumulation
"""

import logging
from typing import Any, Dict, List, Optional, Protocol, Tuple

import networkx as nx

from .graph_types import EdgeType, EnrichedSegment
from .builder import ForestBuilder
from .models import AtlasTree, AtlasTreeNode

logger = logging.getLogger(__name__)

_PREVIEW_LEN = 800


class PartitionManager(Protocol):
    """Minimal interface for partition managers."""
    segments: Dict[str, EnrichedSegment]
    graph: nx.DiGraph


class ForestAtlasSynthesis:
    """
    Forest Atlas: importance-ordered tree synthesis.

    Default mode builds balanced forests via round-robin Prim's
    with IDF importance, 4-pass pruning, and doc-order sort.
    This is the algorithm that won the test matrix across 9 documents.
    """

    def __init__(self):
        self.description = (
            "Forest Atlas: importance-ordered tree synthesis "
            "with IDF scoring, 4-pass pruning, and doc-order sort"
        )

    def get_strategy_name(self) -> str:
        return "forest_atlas"

    def generate_document(
        self,
        manager: PartitionManager,
        strategy_params: Dict[str, Any],
    ) -> str:
        """
        Generate a document.

        strategy_params:
            tau: float (default 0.2) -- pruning threshold
            max_trees: int (default 8) -- max forest trees
            document_style: str (default 'technical')
            structure_only: bool (default False) -- no LLM, tree traversal only
            _model_provider: ModelProvider -- for LLM synthesis mode
            mode: str -- "default", "accumulated", "reranker", "llm"
        """
        mode = strategy_params.get('mode', 'default')
        tau = strategy_params.get('tau', 0.2)
        max_trees = strategy_params.get('max_trees', 8)
        style = strategy_params.get('document_style', 'technical')
        structure_only = strategy_params.get('structure_only', False)
        model_provider = strategy_params.get('_model_provider')
        max_tokens = strategy_params.get('max_tokens_per_section', 800)

        # Prepare graph
        nx_graph, segments = self._prepare_graph(manager)
        if not segments:
            return "No content available for synthesis."
        if len(segments) <= 3:
            return self._simple_output(segments)

        doc_order = {sid: i for i, sid in enumerate(segments.keys())}

        # Dispatch by mode
        if mode == "accumulated":
            return self._mode_accumulated(
                nx_graph, segments, doc_order, strategy_params
            )
        if mode == "reranker":
            return self._mode_reranker(segments, strategy_params)
        if mode == "llm":
            return self._mode_llm(
                nx_graph, segments, doc_order, strategy_params
            )

        # Default: Step 10 + DocOrder
        logger.info(
            f"ForestAtlas: default mode (tau={tau}, max_trees={max_trees}, "
            f"style={style})"
        )

        builder = ForestBuilder()
        forest = builder.build_forest(
            nx_graph, segments,
            max_trees=max_trees,
            min_root_importance=0.15,
        )
        if tau > 0:
            pruned = builder.prune_forest(forest, tau, source_graph=nx_graph)
            forest = pruned.forest

        if not forest.trees:
            return "Forest construction produced no trees."

        # Doc-order sorted topic lists
        topic_lists = []
        for tree in forest.trees:
            sids = [n.segment_id for n in tree.iter_dfs()]
            topic_lists.append(sorted(sids, key=lambda s: doc_order.get(s, 0)))

        # Assembly
        if structure_only or model_provider is None:
            return self._assemble_structural(topic_lists, segments, forest)

        return self._assemble_with_llm(
            topic_lists, segments, forest, model_provider, style, max_tokens
        )

    # -- Graph preparation --

    def _prepare_graph(self, manager) -> Tuple[nx.DiGraph, Dict[str, EnrichedSegment]]:
        nx_graph = nx.DiGraph()
        segments: Dict[str, EnrichedSegment] = {}
        for seg_id, segment in manager.segments.items():
            tag = getattr(segment, 'tag', 'KEEP')
            if tag != 'REMOVE':
                nx_graph.add_node(seg_id)
                segments[seg_id] = segment

        source_graph = getattr(manager, 'enriched_graph', None) or getattr(manager, 'graph', None)
        if source_graph is not None:
            for u, v, data in source_graph.edges(data=True):
                if u in segments and v in segments:
                    nx_graph.add_edge(u, v, **data)

        logger.info(f"ForestAtlas: {len(segments)} segments, {nx_graph.number_of_edges()} edges")
        return nx_graph, segments

    # -- Structure-only assembly (no LLM) --

    def _assemble_structural(self, topic_lists, segments, forest) -> str:
        parts = [f"# Document ({len(topic_lists)} sections)\n"]

        for i, sids in enumerate(topic_lists):
            # Section header from most important segment
            imp = forest.importance_scores if forest else {}
            best_sid = max(sids, key=lambda s: imp.get(s, 0)) if sids else None
            if best_sid:
                seg = segments[best_sid]
                label = self._make_label(seg)
                parts.append(f"\n## {i+1}. {label}")
            else:
                parts.append(f"\n## Section {i+1}")

            for sid in sids:
                seg = segments.get(sid)
                if not seg:
                    continue
                if seg.tag in ('CODE', 'MATH'):
                    parts.append(seg.content)
                elif seg.tag == 'HEADER':
                    parts.append(seg.content)
                else:
                    parts.append(seg.content)

            parts.append("\n---")

        return "\n\n".join(parts)

    def _make_label(self, seg) -> str:
        if seg.tag == 'HEADER':
            return seg.content[:80].lstrip('#').strip()
        if seg.tag == 'CODE':
            first = seg.content.split('\n')[0].strip('`').strip()
            if first.startswith('python'):
                first = first[6:].strip()
            for prefix in ('class ', 'def '):
                if prefix in first:
                    name = first[first.index(prefix):].split('(')[0].split(':')[0]
                    return name.strip()
            return first[:60] if first else "Code block"
        return seg.content[:80].replace('\n', ' ').strip()

    # -- LLM synthesis --

    def _assemble_with_llm(self, topic_lists, segments, forest, model_provider, style, max_tokens):
        imp = forest.importance_scores if forest else {}

        # Skeleton from section roots
        root_previews = []
        for i, sids in enumerate(topic_lists):
            best_sid = max(sids, key=lambda s: imp.get(s, 0))
            seg = segments[best_sid]
            root_previews.append(
                f"Section {i+1}: {seg.content[:400].replace(chr(10), ' ')}"
            )

        skeleton_prompt = (
            f"Create a document outline from these {len(topic_lists)} sections:\n\n"
            + "\n".join(root_previews) + "\n\n"
            f"Style: {_STYLE_INSTRUCTIONS.get(style, _STYLE_INSTRUCTIONS['technical'])}\n"
            f"Write the skeleton:"
        )
        try:
            skeleton = model_provider.generate(skeleton_prompt, max_tokens=600)
        except Exception:
            skeleton = "\n".join(f"## {p[:80]}" for p in root_previews)

        # Per-section synthesis
        sections = []
        for sids in topic_lists:
            content_parts = []
            for sid in sids:
                seg = segments.get(sid)
                if not seg:
                    continue
                if seg.tag in ('CODE', 'MATH'):
                    content_parts.append(seg.content)
                else:
                    content_parts.append(seg.content[:500])

            combined = "\n\n".join(content_parts[:15])
            prompt = (
                f"Write a section from this content.\n"
                f"Preserve ALL code blocks verbatim.\n"
                f"Style: {_STYLE_INSTRUCTIONS.get(style, 'technical')}\n\n"
                f"{combined}\n\nWrite:"
            )
            try:
                sections.append(model_provider.generate(prompt, max_tokens=max_tokens))
            except Exception:
                sections.append("\n\n".join(content_parts[:5]))

        if len(sections) == 1:
            return sections[0]

        # Assembly
        sections_text = "\n\n---\n\n".join(
            f"Section {i+1}:\n{s[:600]}" for i, s in enumerate(sections)
        )
        prompt = (
            f"Assemble into a coherent document.\n"
            f"Skeleton:\n{skeleton[:400]}\n\n"
            f"Sections:\n{sections_text}\n\n"
            f"Style: {_STYLE_INSTRUCTIONS.get(style, 'technical')}\nWrite:"
        )
        try:
            return model_provider.generate(prompt, max_tokens=max_tokens * 2)
        except Exception:
            return "\n\n".join(sections)

    # -- Alternative modes (opt-in) --

    def _mode_accumulated(self, nx_graph, segments, doc_order, params):
        from .accumulator import AccumulatedIndexBuilder
        indexer = AccumulatedIndexBuilder()
        index = indexer.build(
            nx_graph, segments,
            n_topics=params.get('n_topics', 5),
            n_subtopics=params.get('n_subtopics', 3),
            tau=params.get('tau', 0.2),
        )
        parts = [f"# Document ({len(index.topics)} topics)\n"]
        for topic in index.topics:
            parts.append(f"\n## {topic.label}")
            for st in topic.subtopics:
                if st.forest:
                    for tree in st.forest.trees:
                        for node in tree.iter_dfs():
                            seg = segments.get(node.segment_id)
                            if seg:
                                parts.append(seg.content)
            parts.append("\n---")
        return "\n\n".join(parts)

    def _mode_reranker(self, segments, params):
        from .reranker import RerankerPipeline
        device = params.get('reranker_device', 'cuda')
        model = params.get('reranker_path', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
        pipeline = RerankerPipeline(model_name=model, device=device)
        return pipeline.index_and_assemble(
            segments, n_topics=params.get('n_topics', 5)
        )

    def _mode_llm(self, nx_graph, segments, doc_order, params):
        from .llm_accumulator import LLMAccumulatedForest
        provider = params.get('_model_provider')
        if not provider:
            raise ValueError("LLM mode requires _model_provider")
        acc = LLMAccumulatedForest(
            model_provider=provider,
            max_depth=params.get('max_depth', 2),
            tau=params.get('tau', 0.2),
        )
        topic_lists = acc.build(segments, nx_graph)
        topic_lists = [
            sorted(t, key=lambda s: doc_order.get(s, 0)) for t in topic_lists
        ]
        return self._assemble_structural(topic_lists, segments, None)

    def _simple_output(self, segments):
        return "\n\n".join(seg.content for seg in segments.values())


_STYLE_INSTRUCTIONS = {
    'technical': "Detailed technical section. Preserve ALL code, formulas, implementation specifics.",
    'narrative': "Flowing narrative. Emphasize the 'why' and conceptual journey.",
    'loose_threads': "Focus on unexplored ideas, alternatives, open questions.",
    'unified': "Balanced: technical details with clear narrative flow.",
    'combined': "Comprehensive: [TECHNICAL] details, [NARRATIVE] story, [LOOSE THREAD] open areas.",
}
