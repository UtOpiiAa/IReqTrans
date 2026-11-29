# IReqTrans

IReqTrans is an automatic translation system for converting natural-language railway signaling safety requirements into formal LSpec specifications. It uses dynamic retrieval-augmented generation (Dynamic-RAG).

A related paper was published at QRS 2026.

## Project Structure

```
rellm_v2/
├── config/                     # Configuration
│   ├── __init__.py             # Configuration classes and loaders
│   └── default.yaml            # Default configuration
│
├── rag/                        # RAG implementation
│   ├── __init__.py             # RAG method registry
│   ├── models/                 # Retrieval strategies
│   │   ├── no_rag.py           # Zero-shot generation
│   │   ├── basic_rag.py        # Single retrieval followed by generation
│   │   ├── token_rag.py        # Attention and entropy-triggered retrieval
│   │   ├── fixed_length_rag.py # Length-triggered retrieval
│   │   ├── fixed_sentence_rag.py # Sentence-boundary-triggered retrieval
│   │   ├── flare_rag.py        # Low-confidence-triggered retrieval
│   │   └── dragin.py           # Hallucination detection and backtracking retrieval
│   ├── retriever/              # Retrieval engines
│   │   ├── base.py             # Retriever base class
│   │   ├── bm25_retriever.py   # BM25 keyword retrieval
│   │   ├── embedding_retriever.py # NumPy-based embedding retrieval
│   │   └── hybrid_engine.py    # Weighted hybrid retrieval
│   └── prompts/                # Prompt templates
│       ├── rag_prompt.py       # User prompt template
│       ├── system_prompt.py    # System prompt builder
│       └── template_adapter.py # Prompt format adapter for supported models
│
├── knowledge_extractor/         # Knowledge extraction
│   ├── extractor.py            # Extractor using an external LLM API
│   └── merger.py               # Deduplication and knowledge merging
│
├── lspec_parser/                # LSpec parser
│   ├── ast_nodes.py             # AST node definitions
│   ├── lexer.py                 # Lexer
│   ├── parser.py                # Grammar parser
│   ├── batch_parse.py           # Batch parsing
│   └── merge_code.py            # Parsed-result merging
│
├── evaluation/                  # Evaluation
│   ├── evaluate.py              # Core evaluation logic
│   ├── batch_evaluate.py        # Batch evaluation
│   ├── analyze_results.py       # Result analysis and visualization
│   └── metrics/                 # Evaluation metrics
│       ├── base.py              # Metric base class
│       ├── exact_match.py       # Exact match
│       ├── edit_similarity.py   # Edit similarity
│       ├── token_f1.py          # Token-level F1
│       ├── code_bert.py         # CodeBERT similarity
│       ├── codebleu.py          # CodeBLEU similarity
│       └── syntax_correctness.py # Syntax validity
│
├── utils/                      # Shared utilities
│   ├── file_utils.py           # Excel, text, and JSON I/O
│   ├── llm_client.py           # Local model loading, generation, and attention analysis
│   └── embedding_client.py     # Local embedding generation
│
├── scripts/                    # Command-line entry points
│   ├── run.py                  # Run a single inference method
│   ├── run_all_methods.py      # Run all RAG methods
│   ├── merge_results.py        # Merge partitioned results
│   ├── extract_knowledge.py    # Extract knowledge
│   └── merge_knowledge.py      # Merge extracted knowledge
│
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure the system

Edit `config/default.yaml` to set the model and knowledge-base paths:

```yaml
llm:
  model_name: "/path/to/Qwen3-8B"

embedding:
  model_name: "/path/to/Qwen3-Embedding-0.6B"

rag:
  knowledge_path: "knowledge/om_knowledge.xlsx"
```

### 3. Run inference

```bash
# Run one method
python -m scripts.run --method BasicRAG --model-path /path/to/model

# Run TokenRAG with an adjustable attention threshold
python -m scripts.run --method TokenRAG --model-path /path/to/model --attention-threshold-percentile 75

# FLARE
python -m scripts.run --method FlareRAG --model-path /path/to/model

# Run DRAG in parallel partitions
python -m scripts.run --method DRAG --model-path /path/to/model --task-id 0 --total-tasks 4
python -m scripts.run --method DRAG --model-path /path/to/model --task-id 1 --total-tasks 4
```

### 4. Run every RAG method

```bash
python -m scripts.run_all_methods --model-path /path/to/model
```

### 5. Extract knowledge

```bash
# Configure extraction.api in config/default.yaml first
python -m scripts.extract_knowledge

# Merge the extracted knowledge
python -m scripts.merge_knowledge
```

### 6. Parse LSpec files

```bash
python -m lspec_parser.batch_parse --input-dir /path/to/lspec_files --output-dir /path/to/output
```

### 7. Evaluate results

```bash
# Evaluate a single result file
python -m evaluation.batch_evaluate --results_dir /path/to/results --output eval_results.xlsx

# Compare multiple methods
python -m evaluation.batch_evaluate --results_dir /path/to/results --batch_dirs

# Analyze evaluation results
python -m evaluation.analyze_results analyze --input eval_results.xlsx

# Compare methods
python -m evaluation.analyze_results compare --dir /path/to/eval_results/
```

## Supported RAG Methods

| Method | Description |
|--------|-------------|
| NoRAG | Generates output without retrieval |
| BasicRAG | Retrieves once, then generates output |
| TokenRAG | Uses token-level attention and entropy to trigger retrieval |
| FixedLengthRAG | Triggers retrieval at fixed lengths |
| FixedSentenceRAG | Triggers retrieval at sentence boundaries (semicolons) |
| FlareRAG | Uses low-confidence detection to trigger retrieval |
| DRAG | Detects hallucinations and retrieves again from an earlier point |

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| ExactMatch | Exact matching rate |
| EditSimilarity | Levenshtein edit similarity |
| TokenF1 | Token-level F1 score |
| CodeBERTScore | CodeBERT semantic similarity; requires `code_bert_score` |
| CodeBLEU | CodeBLEU code similarity; requires `codebleu` |
| SyntaxCorrectness | LSpec syntax validity |

## Configuration

Configuration is centralized in `config/default.yaml`. The main sections are:

- **llm**: Model path, temperature, and maximum token count
- **embedding**: Embedding model settings
- **rag**: Retrieval parameters, including `top_k`, weights, and hallucination thresholds
- **extraction**: Knowledge-extraction API settings
- **output**: Output directory

## Changes from Earlier Versions

1. **Centralized configuration:** Paths and parameters are stored in a YAML file instead of being hard-coded.
2. **Separate modules:** Knowledge extraction and RAG inference are independent modules.
3. **Shared utilities:** File, LLM, and embedding operations are consolidated under `utils/`.
4. **Consistent naming:** Files use `snake_case`, while classes use `PascalCase`.
5. **Reduced redundancy:** Obsolete `llmClient/` code, `_old` methods, and unused components were removed.
6. **Unified entry points:** Run scripts are collected under `scripts/` and use `python -m scripts.<module>` commands.
