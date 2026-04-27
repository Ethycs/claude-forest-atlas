---
name: forest-atlas
description: "Synthesize documents using Forest Atlas: importance-ordered tree construction with information-theoretic pruning. Use when the user asks to 'synthesize a document', 'create a multi-resolution summary', 'run forest atlas', 'summarize with importance pruning', or wants structured document synthesis with controllable detail level (tau threshold)."
argument-hint: <input-file> [--tau 0.3] [--style technical|narrative|unified] [--model qwq:32b]
allowed-tools:
  - Read
  - Write
  - Bash
  - Glob
  - Grep
---

# /forest-atlas: Document Synthesis via Importance-Ordered Trees

Synthesize a document using the Forest Atlas algorithm. This builds importance-ranked spanning trees from the document's semantic graph, prunes low-importance leaves and bridges, and generates output via skeleton-first tiered prompting.

## Arguments

`$ARGUMENTS`

## How to Run

### 1. Find the forest-atlas package

Look for `claude-forest-atlas/` in the project root or check if `forest_atlas` is importable:

```bash
python -c "import forest_atlas; print('OK')" 2>/dev/null || echo "Not installed"
```

If not installed, check for and install from the submodule:

```bash
ls claude-forest-atlas/pyproject.toml && cd claude-forest-atlas && pip install -e . && cd ..
```

### 2. Parse arguments

Parse the user's arguments from `$ARGUMENTS`. Defaults:
- `--tau 0.0` (no pruning; 0.3 = moderate, 0.5 = aggressive)
- `--style technical` (also: narrative, unified, loose_threads, combined)
- `--model qwq:32b` (any Ollama model)
- `--max-trees 10`
- `--max-tokens 500` (per section)
- `--mock` (test without LLM)

### 3. Run synthesis

```bash
python -m forest_atlas.cli <input-file> --tau 0.3 --style technical --model qwq:32b
```

Or for multi-resolution output (multiple tau values):

```bash
python -m forest_atlas.cli <input-file> --tau 0.0 -o full.md
python -m forest_atlas.cli <input-file> --tau 0.3 -o moderate.md
python -m forest_atlas.cli <input-file> --tau 0.5 -o summary.md
```

### 4. Programmatic usage

```python
from forest_atlas.cli import run

result = run(
    text=open("input.txt").read(),
    model="qwq:32b",
    tau=0.3,
    style="technical",
)
print(result)
```

## Algorithm Summary

1. **Segment** text on headers, code blocks, paragraphs
2. **Build graph** with proximity + structural edges
3. **Score importance** via PageRank + edge-type weighting
4. **Redundancy discount** demotes segments covered by higher-importance neighbors (~63% submodular optimal)
5. **Build forest** via Prim's max-spanning from diverse high-importance roots
6. **4-pass pruning** at threshold tau:
   - Leaf pruning (remove low-importance terminal nodes)
   - Bridge compression (bypass filler between important nodes, unless high edge signal)
   - Importance redistribution (flow removed nodes' weight to surviving neighbors)
   - Small-tree adoption (merge singletons into nearest large tree)
7. **Skeleton-first synthesis** via LLM: roots -> tier-1 -> tier-2 -> assembly

## Key Properties

- **Zero indexing cost**: no LLM calls to build the forest
- **Multi-resolution**: same forest, different tau = different detail levels
- **No low-importance bridges**: proven structural guarantee
- **Redundancy elimination**: ~(1-1/e) optimal via submodular greedy
- **Successive refinement**: optimal for tree-structured sources (Equitz & Cover, 1991)

## Styles

| Style | Focus |
|-------|-------|
| technical | Code, formulas, implementation details |
| narrative | Conceptual journey, "why" over "how" |
| unified | Balanced technical + narrative |
| loose_threads | Unexplored ideas, open questions |
| combined | All three, labeled [TECHNICAL], [NARRATIVE], [LOOSE THREAD] |
