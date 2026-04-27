#!/usr/bin/env python3
"""
Forest Atlas CLI
================
Default: Step 10 + DocOrder (IDF importance, Prim's forest, 4-pass pruning, doc-order sort).

Usage:
    forest-atlas input.txt                           # structure-only, instant
    forest-atlas input.txt --tau 0.3                 # more aggressive pruning
    forest-atlas input.txt --model qwq:latest        # with LLM synthesis
    forest-atlas input.txt --mode reranker --device cuda  # cross-encoder mode
"""

import argparse
import logging
from dataclasses import dataclass
from typing import Dict, Optional

import networkx as nx

from .graph_types import EnrichedSegment
from .segmenter import segment_and_build_graph
from .strategy import ForestAtlasSynthesis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("forest_atlas")


@dataclass
class SimpleManager:
    """Minimal PartitionManager for standalone use."""
    segments: Dict[str, EnrichedSegment]
    graph: nx.DiGraph


def run(
    text: str,
    tau: float = 0.2,
    max_trees: int = 8,
    style: str = "technical",
    structure_only: bool = True,
    mode: str = "default",
    model: Optional[str] = None,
    host: Optional[str] = None,
    num_ctx: int = 8192,
    reranker_path: Optional[str] = None,
    device: str = "cuda",
    mock: bool = False,
) -> str:
    """
    Run Forest Atlas on raw text.

    Default: structure-only (no LLM, instant).
    Pass model= for LLM synthesis, or mode="reranker" for cross-encoder.
    """
    # Build provider if needed
    provider = None
    if model and not structure_only:
        if mock:
            from .provider import MockModelProvider
            provider = MockModelProvider()
        else:
            try:
                from .gemini_provider import LiteLLMProvider
                provider = LiteLLMProvider(model=model)
            except Exception:
                from .provider import OllamaProvider
                provider = OllamaProvider(model=model, host=host, num_ctx=num_ctx)

    segments, graph = segment_and_build_graph(text)
    if not segments:
        return "No content to process."

    manager = SimpleManager(segments=segments, graph=graph)
    strategy = ForestAtlasSynthesis()

    return strategy.generate_document(
        manager,
        strategy_params={
            "_model_provider": provider,
            "tau": tau,
            "max_trees": max_trees,
            "document_style": style,
            "structure_only": structure_only and provider is None,
            "mode": mode,
            "reranker_path": reranker_path,
            "reranker_device": device,
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description="Forest Atlas: importance-ordered tree synthesis"
    )
    parser.add_argument("input", help="Path to input text file")
    parser.add_argument("--tau", type=float, default=0.2, help="Pruning threshold")
    parser.add_argument("--max-trees", type=int, default=8)
    parser.add_argument("--style", default="technical",
                        choices=["technical", "narrative", "unified", "loose_threads", "combined"])
    parser.add_argument("--mode", default="default",
                        choices=["default", "accumulated", "reranker", "llm"],
                        help="Pipeline mode (default=Step10+DocOrder)")
    parser.add_argument("--model", default=None,
                        help="LLM model for synthesis (enables LLM mode)")
    parser.add_argument("--host", default=None, help="Ollama host URL")
    parser.add_argument("--device", default="cuda", help="Device for reranker")
    parser.add_argument("--reranker", default=None, dest="reranker_path",
                        help="Cross-encoder model name for reranker mode")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("-o", "--output", default=None, help="Output file")

    args = parser.parse_args()

    with open(args.input) as f:
        text = f.read()

    logger.info(f"Input: {len(text)} chars, mode={args.mode}, tau={args.tau}")

    result = run(
        text=text,
        tau=args.tau,
        max_trees=args.max_trees,
        style=args.style,
        structure_only=args.model is None,
        mode=args.mode,
        model=args.model,
        host=args.host,
        num_ctx=args.num_ctx,
        reranker_path=args.reranker_path,
        device=args.device,
        mock=args.mock,
    )

    if args.output:
        with open(args.output, "w") as f:
            f.write(result)
        logger.info(f"Written to {args.output}")
    else:
        print(result)


if __name__ == "__main__":
    main()
