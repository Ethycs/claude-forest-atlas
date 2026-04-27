#!/usr/bin/env python3
"""
Forest Atlas CLI
================
Command-line interface for running Forest Atlas document synthesis.

Usage:
    forest-atlas input.txt
    forest-atlas input.txt --model qwq:32b --tau 0.3 --style narrative
    python -m forest_atlas.cli input.txt --help
"""

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import Dict, Optional

import networkx as nx

from .graph_types import EnrichedSegment
from .segmenter import segment_and_build_graph
from .builder import ForestBuilder
from .strategy import ForestAtlasSynthesis
from .provider import OllamaProvider, MockModelProvider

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
    model: str = "qwq:32b",
    host: Optional[str] = None,
    tau: float = 0.0,
    max_trees: int = 10,
    style: str = "technical",
    skeleton_only: bool = False,
    max_tokens: int = 500,
    num_ctx: int = 8192,
    mock: bool = False,
) -> str:
    """
    Run Forest Atlas on raw text.

    Args:
        text: Document text to synthesize
        model: Ollama model name
        host: Ollama host URL (default: OLLAMA_HOST env or localhost)
        tau: Pruning threshold (0=none, 0.3=moderate, 0.5=aggressive)
        max_trees: Maximum number of trees
        style: Document style (technical/narrative/unified/loose_threads/combined)
        skeleton_only: Return skeleton only (roots, no expansion)
        max_tokens: Max tokens per section
        num_ctx: Ollama context window
        mock: Use MockModelProvider (for testing without LLM)

    Returns:
        Generated document text
    """
    if mock:
        provider = MockModelProvider()
    else:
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
            "skeleton_only": skeleton_only,
            "max_tokens_per_section": max_tokens,
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description="Forest Atlas: importance-ordered tree synthesis"
    )
    parser.add_argument("input", help="Path to input text file")
    parser.add_argument("--model", default="qwq:32b", help="Ollama model name")
    parser.add_argument("--host", default=None, help="Ollama host URL")
    parser.add_argument("--tau", type=float, default=0.0, help="Pruning threshold")
    parser.add_argument("--max-trees", type=int, default=10)
    parser.add_argument("--style", default="technical",
                        choices=["technical", "narrative", "unified", "loose_threads", "combined"])
    parser.add_argument("--skeleton-only", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--mock", action="store_true", help="Use mock provider (no LLM)")
    parser.add_argument("-o", "--output", default=None, help="Output file")

    args = parser.parse_args()

    with open(args.input) as f:
        text = f.read()

    logger.info(f"Input: {len(text)} chars, model={args.model}, tau={args.tau}, style={args.style}")

    result = run(
        text=text,
        model=args.model,
        host=args.host,
        tau=args.tau,
        max_trees=args.max_trees,
        style=args.style,
        skeleton_only=args.skeleton_only,
        max_tokens=args.max_tokens,
        num_ctx=args.num_ctx,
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
