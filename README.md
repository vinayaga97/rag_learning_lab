# RAG Chunking Lab

Hands-on comparison of chunking strategies and vector databases for RAG.

The codebase is organized around the five RAG layers, each in its own subpackage:

```
ingest   →   chunkers   →   embed   →   stores   →   llm
  ↑            ↑              ↑            ↑           ↑
PDFs   →    Page    →    Chunk    →    vector   →   Hit  → answer
```

`rag_lab.pipeline` wires all five together end-to-end. `rag_lab.experiment`
holds the chunk → embed → index → measure loop that the bench CLI and the
Gradio comparison tabs both call into.

## Setup

```bash
pip install -e .            # editable install of the rag_lab package
pip install -e ".[dev]"     # plus pytest + pyright
```

Drop PDFs into `papers/` (4 are included).
Optional: put `OPENAI_API_KEY=sk-...` in `.env` to enable the LLM answer step.

## Usage

```bash
# Gradio UI (6 tabs: visualizer, explorer, comparison, vector DB, eval matrix, RAG Q&A)
python app.py

# One CLI for every benchmark
python -m rag_lab.bench chunkers
python -m rag_lab.bench stores --query "What is multi-head attention?"
python -m rag_lab.bench matrix

# End-to-end retrieval + generation
python -m rag_lab.pipeline "What is multi-head attention?"
python -m rag_lab.pipeline "What optimizer is used?" --chunker section --store faiss

# Contract tests for every chunker and every store
pytest tests/
```

## Package layout

```
src/rag_lab/
├── __init__.py             # re-exports Chunker, VectorStore, Page, Chunk, Hit
├── types.py                # data shapes: Page, Chunk, Hit, GoldenItem (TypedDicts)
├── registry.py             # single source of truth for chunker & store keys
├── experiment.py           # run_combo, run_matrix, query_stores
├── pipeline.py             # end-to-end RAG (CLI entry point)
├── bench.py                # `python -m rag_lab.bench …`
│
├── ingest/                 # PDFs → list[Page]
│   └── pdf_loader.py
├── chunkers/               # list[Page] → list[Chunk]
│   ├── base.py             # Chunker Protocol  ← the chunker interface
│   ├── recursive.py
│   ├── character.py
│   ├── section_wise.py
│   └── semantic.py
├── embed/                  # list[str] → np.ndarray
│   └── sentence_transformer.py
├── stores/                 # vectors + chunks → searchable index
│   ├── base.py             # VectorStore Protocol  ← the store interface
│   ├── faiss_store.py
│   ├── qdrant_store.py
│   └── chroma_store.py
├── llm/                    # (question, context) → answer
│   └── openai_client.py
└── eval/                   # retrieval-quality metrics
    ├── metrics.py
    ├── golden.py
    └── golden_set.json
```

## Interfaces

The two layer interfaces are runtime-checkable Protocols, re-exported from
the top-level package for convenience:

```python
from rag_lab import Chunker, VectorStore, Page, Chunk, Hit
```

### `Chunker` — `rag_lab.chunkers.base.Chunker`

```python
class Chunker(Protocol):
    def __call__(
        self,
        pages: list[Page],
        chunk_size: int = 800,
        chunk_overlap: int = 80,
    ) -> list[Chunk]: ...
```

A chunker is just a callable. All four built-in chunkers expose a module-level
`chunk` function that satisfies this signature.

### `VectorStore` — `rag_lab.stores.base.VectorStore`

```python
class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...
    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[Hit]: ...

    @property
    def count(self) -> int: ...
```

`FaissStore`, `QdrantStore`, and `ChromaStore` all satisfy this Protocol
structurally — no inheritance required. `isinstance(store, VectorStore)`
works at runtime (it's how the contract test verifies conformance).

## Extending the lab

### Adding a new chunker

1. Write a `chunk(pages, chunk_size=800, chunk_overlap=80) -> list[Chunk]`
   function in a new module under `src/rag_lab/chunkers/`.
2. Register it in `src/rag_lab/registry.py::CHUNKERS` under a short key.
3. Re-run `pytest tests/test_chunker_contract.py` — the parametrized test
   automatically picks it up via the registry and verifies it satisfies the
   `Chunker` Protocol and produces typed chunks.

### Adding a new vector store

1. Write a class with `add`, `search`, and a `count` property in a new
   module under `src/rag_lab/stores/`.
2. Add it to `STORE_NAMES` and the `build_store` switch in
   `src/rag_lab/registry.py`.
3. Re-run `pytest tests/test_store_contract.py` — the test loops over
   `STORE_NAMES`, runs a 5-vector round-trip, and confirms it satisfies the
   `VectorStore` Protocol.

## Chunking methods

| Method | How it splits | Strength | Weakness |
|--------|--------------|----------|----------|
| Recursive | Paragraph → line → space → char fallback | Consistent sizes | No semantic awareness |
| Character | Single separator only | Simple | Oversized chunks, silent truncation |
| Section-wise | Regex header detection | Preserves paper structure | Pattern-dependent |
| Semantic | Embedding similarity drops | Topic-aligned boundaries | Slow (embeds during chunking) |

## Experiments to try

- Change `--chunk-size` from 800 to 200 and rerun `bench matrix`
- Add more PDFs to `papers/` and rerun
- Edit `src/rag_lab/eval/golden_set.json` with your own questions
