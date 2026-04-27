---
name: forest-atlas
description: "Synthesize documents using Forest Atlas: accumulated-index multi-pass topic discovery with importance-ordered trees. Use when the user asks to 'synthesize a document', 'create a multi-resolution summary', 'run forest atlas', 'discover topics in a document', 'index and synthesize', or wants structured document synthesis with controllable detail level."
argument-hint: <input-file> [--tau 0.2] [--topics 5] [--style technical|narrative] [--structure-only]
allowed-tools:
  - Read
  - Write
  - Bash
  - Glob
  - Grep
---

# /forest-atlas — Accumulated-Index Document Synthesis

Synthesize a document via 3-pass accumulated indexing:
1. **Survey**: cluster segments by IDF-cosine similarity into topics
2. **Focus**: re-score within each topic, discover subtopics
3. **Structure**: build importance-ordered trees within each subtopic
4. **Synthesize**: topic skeleton -> per-topic LLM synthesis -> assembly

## Arguments

`$ARGUMENTS`

## How to Run

### 1. Ensure installed

```bash
cd claude-forest-atlas && pixi install
```

### 2. Parse arguments and run

```bash
cd claude-forest-atlas && pixi run python -m forest_atlas.cli $ARGUMENTS
```

### 3. Key modes

**Structure-only (no LLM needed):**
```bash
pixi run python -m forest_atlas.cli <file> --structure-only -o output.md
```

**With LLM synthesis:**
```bash
pixi run python -m forest_atlas.cli <file> --model qwq:latest --tau 0.2 --style technical -o output.md
```

**Multi-resolution (same index, different pruning):**
```bash
pixi run python -m forest_atlas.cli <file> --structure-only --tau 0.0 -o full.md
pixi run python -m forest_atlas.cli <file> --structure-only --tau 0.3 -o moderate.md
pixi run python -m forest_atlas.cli <file> --structure-only --tau 0.5 -o summary.md
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--tau` | 0.2 | Pruning threshold (0=none, 0.3=moderate, 0.5=aggressive) |
| `--topics` | 5 | Number of top-level topics to discover |
| `--subtopics` | 3 | Subtopics per topic |
| `--style` | technical | Style: technical, narrative, unified, loose_threads, combined |
| `--structure-only` | off | Output indexed structure without LLM (fast, free) |
| `--skeleton-only` | off | Output topic skeleton only |
| `--model` | qwq:32b | Ollama model for synthesis |
| `--mock` | off | Use mock provider for testing |
| `-o` | stdout | Output file |

## Programmatic Usage

```python
from forest_atlas.cli import run

# Structure only (no LLM)
doc = run(text=open("input.txt").read(), structure_only=True, tau=0.3, n_topics=5)

# With LLM
doc = run(text=open("input.txt").read(), model="qwq:latest", tau=0.2, style="technical")
```

## Pipeline

```
Document (100K+ chars)
  |
  | Pass 1: Survey (IDF clustering)
  v
5 Topics (labeled by top IDF terms)
  |
  | Pass 2: Focus (local re-scoring)
  v
15 Subtopics (within each topic)
  |
  | Pass 3: Structure (tree building + pruning)
  v
~30 Trees (importance-ordered, pruned at tau)
  |
  | Synthesis: skeleton -> per-topic -> assembly
  v
Coherent Document
```

## Key Properties

- **Zero indexing cost**: all 3 passes are algorithmic (IDF, clustering, Prim's). No LLM calls until synthesis.
- **Topic discovery**: auto-labels topics from top IDF terms
- **Thematic grouping**: segments about the same topic cluster together regardless of document position
- **Multi-resolution**: same index, different tau = different detail levels
- **Code preservation**: CODE/MATH segments included verbatim, never summarized
- **Structure-only mode**: produces organized documents without any LLM, useful for inspection or cheap processing
