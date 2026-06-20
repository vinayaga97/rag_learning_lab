"""RAG Chunking Lab — Gradio UI.

This file is pure presentation glue. All work flows through:
- rag_lab.ingest       (PDF → Page)
- rag_lab.chunkers     (Page → Chunk)
- rag_lab.embed        (text → vector)
- rag_lab.stores       (Chunk + vector → searchable index)
- rag_lab.llm          (retrieved context → generated answer)
- rag_lab.experiment   (the shared chunk/embed/index/measure loop)

Usage:
    python app.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import fitz
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from rag_lab.chunkers import character, recursive, section_wise, semantic
from rag_lab.embed.sentence_transformer import embed_query, embed_texts
from rag_lab.eval.golden import load_golden
from rag_lab.eval.metrics import recall_at_k, reciprocal_rank
from rag_lab.eval.diagnostics import TOKEN_LIMIT, run_sweep
from rag_lab.experiment import chunk_pages, query_stores, run_matrix
from rag_lab.ingest.pdf_loader import load_all_pdfs
from rag_lab.llm.openai_client import SYSTEM_MSG, USER_TEMPLATE, generate
from rag_lab.registry import (
    CHUNKER_DISPLAY,
    CHUNKERS,
    STORE_DISPLAY,
    build_store,
)
from rag_lab.types import Page
from rag_lab.vectordb import (
    DB_DIR,
    build_persistent_db,
    get_records,
    list_collections,
)

REPO_ROOT = Path(__file__).resolve().parent
PAPERS_DIR = str(REPO_ROOT / "papers")

CHUNK_COLORS_HTML = ["#dbeafe", "#fde68a", "#bbf7d0", "#fbcfe8", "#ddd6fe", "#fed7aa"]
CHUNK_COLORS_RGB = [
    (219, 234, 254), (253, 230, 138), (187, 247, 208),
    (251, 207, 232), (221, 214, 254), (254, 215, 170),
]

_pages_cache: list[Page] | None = None
_golden_cache = None


def get_pages() -> list[Page]:
    global _pages_cache
    if _pages_cache is None:
        _pages_cache = load_all_pdfs(PAPERS_DIR)
    return _pages_cache


def get_golden():
    global _golden_cache
    if _golden_cache is None:
        _golden_cache = load_golden()
    return _golden_cache


# ── Tab 1: Page Visualizer ──


def _render_page_with_chunks(pdf_path, page_number, chunker_fn, chunk_kwargs, dpi=150):
    doc = fitz.open(pdf_path)
    page_number = min(page_number, len(doc) - 1)
    page = doc[page_number]

    words = sorted(page.get_text("words"), key=lambda w: (w[5], w[6], w[7]))
    text = ""
    offsets = []
    prev_line = None
    for w in words:
        current_line = (w[5], w[6])
        if prev_line is not None and current_line != prev_line:
            text += "\n"
        offsets.append((len(text), w))
        text += w[4] + " "
        prev_line = current_line

    fake_page = [{"page_content": text, "metadata": {"source": pdf_path, "page": page_number}}]
    chunks = chunker_fn(fake_page, **chunk_kwargs)
    chunk_texts = [c["text"] for c in chunks]

    sections_found: list[str] = []
    for c in chunks:
        sec = c["metadata"].get("section")
        if sec and sec not in sections_found:
            sections_found.append(sec)
    section_label = " | ".join(sections_found) if sections_found else None

    starts: list[int] = []
    cursor = 0
    for ct in chunk_texts:
        snippet = ct.strip()[:40]
        idx = text.find(snippet, max(0, cursor - 20))
        if idx == -1:
            idx = text.find(snippet[:15], max(0, cursor - 40))
        starts.append(idx if idx != -1 else cursor)
        cursor = starts[-1] + len(ct) // 2

    bounds = starts + [len(text) + 1]

    def chunk_of(pos: int) -> int:
        for i in range(len(starts)):
            if bounds[i] <= pos < bounds[i + 1]:
                return i
        return max(len(starts) - 1, 0)

    scale = dpi / 72
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for pos, w in offsets:
        ci = chunk_of(pos)
        r, g, b = CHUNK_COLORS_RGB[ci % len(CHUNK_COLORS_RGB)]
        draw.rectangle(
            [w[0] * scale, w[1] * scale, w[2] * scale, w[3] * scale],
            fill=(r, g, b, 140),
        )

    result = Image.alpha_composite(img, overlay).convert("RGB")
    doc.close()
    return result, len(chunks), section_label


def run_page_visualizer(paper_name, page_number, chunk_size, chunk_overlap):
    pdf_path = os.path.join(PAPERS_DIR, paper_name)
    overlap = int(chunk_overlap)
    kwargs = {"chunk_size": int(chunk_size), "chunk_overlap": overlap}

    configs = [
        ("Recursive", recursive.chunk),
        ("Character", character.chunk),
        ("Section-wise", section_wise.chunk),
        ("Semantic", semantic.chunk),
    ]

    gallery_items = []
    for name, fn in configs:
        try:
            img, n_chunks, sections = _render_page_with_chunks(pdf_path, int(page_number), fn, kwargs)
            caption = f"{name} ({n_chunks} chunks)"
            if sections:
                caption += f"\n§ {sections}"
            gallery_items.append((img, caption))
        except Exception as e:
            gallery_items.append((Image.new("RGB", (400, 400), "white"), f"{name} — error: {e}"))

    return gallery_items


# ── Tab 2: Chunking Explorer ──


def run_chunking_explorer(chunker_display, chunk_size, chunk_overlap):
    pages = get_pages()
    cname = CHUNKER_DISPLAY[chunker_display]
    chunks, elapsed = chunk_pages(
        cname, pages, chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap)
    )

    sizes = [len(c["text"]) for c in chunks]
    oversized = sum(1 for s in sizes if s > chunk_size * 1.5)

    stats_md = f"""### {chunker_display} — {len(chunks)} chunks in {elapsed:.3f}s

| Metric | Value |
|--------|-------|
| Total chunks | {len(chunks)} |
| Avg size | {np.mean(sizes):.0f} chars |
| Min size | {min(sizes)} chars |
| Max size | {max(sizes)} chars |
| Std dev | {np.std(sizes):.0f} chars |
| Oversized (>1.5x) | {oversized} |
| Time | {elapsed:.3f}s |
"""

    preview_html = ""
    for i, c in enumerate(chunks[:20]):
        color = CHUNK_COLORS_HTML[i % len(CHUNK_COLORS_HTML)]
        text = c["text"][:300].replace("<", "&lt;").replace("\n", " ")
        section = c["metadata"].get("section", "")
        source = c["metadata"].get("source", "").split("/")[-1]
        label = source + (f" § {section}" if section else "")
        preview_html += (
            f'<div style="background:{color};padding:8px 12px;margin:4px 0;'
            f'border-radius:6px;font-size:13px;line-height:1.5;color:#1a1a1a">'
            f'<strong style="font-size:11px;color:#555">chunk {i+1} · {len(c["text"])} chars · {label}</strong><br>'
            f'{text}{"…" if len(c["text"]) > 300 else ""}</div>'
        )

    if len(chunks) > 20:
        preview_html += f'<div style="color:#888;padding:8px">+ {len(chunks) - 20} more chunks</div>'

    return stats_md, preview_html


# ── Tab 3: Chunking Comparison ──


def run_chunking_comparison(chunk_size, chunk_overlap):
    pages = get_pages()
    rows = []
    for cname in CHUNKERS:
        chunks, elapsed = chunk_pages(
            cname, pages, chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap)
        )
        sizes = [len(c["text"]) for c in chunks]
        rows.append({
            "Chunker": cname,
            "Chunks": len(chunks),
            "Avg Size": f"{np.mean(sizes):.0f}",
            "Min": min(sizes),
            "Max": max(sizes),
            "Oversized": sum(1 for s in sizes if s > chunk_size * 1.5),
            "Time": f"{elapsed:.3f}s",
        })

    header = "| Chunker | Chunks | Avg Size | Min | Max | Oversized | Time |\n"
    header += "|---------|--------|----------|-----|-----|-----------|------|\n"
    body = "".join(
        f"| {r['Chunker']} | {r['Chunks']} | {r['Avg Size']} | {r['Min']} | {r['Max']} | {r['Oversized']} | {r['Time']} |\n"
        for r in rows
    )

    n_papers = len(set(p["metadata"]["source"] for p in pages))
    summary = f"### Chunking Comparison (chunk_size={int(chunk_size)})\n\n"
    summary += f"Loaded {len(pages)} pages from {n_papers} papers\n\n"
    summary += header + body
    summary += "\n\n**Key observations:**\n"
    summary += "- **Character** splitter produces oversized chunks → silently truncated by the embedder's 256-token window\n"
    summary += "- **Semantic** is slowest (embeds every sentence group during chunking)\n"
    summary += "- **Section-wise** preserves paper structure in metadata\n"
    return summary


# ── Tab 4: Vector DB Comparison ──


def run_vectordb_comparison(query, chunker_display, chunk_size, chunk_overlap):
    pages = get_pages()
    golden = get_golden()
    cname = CHUNKER_DISPLAY[chunker_display]
    kwargs = {"chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap)}

    chunks, _ = chunk_pages(cname, pages, **kwargs)
    texts = [c["text"] for c in chunks]
    t0 = time.perf_counter()
    embeddings = embed_texts(texts)
    embed_time = time.perf_counter() - t0
    dim = embeddings.shape[1]

    qe = embed_query(query)

    results_md = f"### Vector DB Comparison\n\n"
    results_md += f"Query: *\"{query}\"* | Chunker: **{chunker_display}** | Chunk size: **{int(chunk_size)}**\n\n"
    results_md += f"Chunks: {len(chunks)} | Embedding time: {embed_time:.2f}s\n\n"

    perf_header = "| Store | Index Time | Query Latency | Recall@5 | MRR | Vectors |\n"
    perf_header += "|-------|-----------|---------------|----------|-----|--------|\n"
    perf_rows = ""
    results_detail = ""

    for display, sname in STORE_DISPLAY.items():
        store = build_store(sname, dim=dim, collection=f"ui-{sname}")
        t0 = time.perf_counter()
        store.add(chunks, embeddings)
        idx_time = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        hits = store.search(qe, k=5)
        qry_time = (time.perf_counter() - t0) * 1000

        recalls, mrrs = [], []
        for item in golden:
            gqe = embed_query(item["question"])
            ghits = store.search(gqe, k=5)
            recalls.append(recall_at_k(ghits, item["evidence"], k=5))
            mrrs.append(reciprocal_rank(ghits, item["evidence"], k=5))
        avg_recall = float(np.mean(recalls))
        avg_mrr = float(np.mean(mrrs))

        perf_rows += f"| {display} | {idx_time:.2f}ms | {qry_time:.2f}ms | {avg_recall:.0%} | {avg_mrr:.3f} | {store.count} |\n"

        results_detail += f"\n#### {display} — Top 3 results\n\n"
        for i, h in enumerate(hits[:3]):
            preview = h["text"][:200].replace("\n", " ")
            results_detail += f"**{i+1}.** (score: {h['score']:.4f})\n> {preview}...\n\n"

    results_md += perf_header + perf_rows
    results_md += (
        "\n**Key point:** Recall is identical across all stores — the chunker decides accuracy, "
        "the DB decides operational characteristics (latency, filtering, persistence).\n"
    )
    results_md += results_detail
    return results_md


# ── Tab 5: Evaluation Matrix ──


def run_evaluation(chunk_size, chunk_overlap):
    pages = get_pages()
    golden = get_golden()
    chunk_kwargs = {"chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap)}
    rows = run_matrix(pages, golden, k=5, chunk_kwargs=chunk_kwargs)

    n_papers = len(set(p["metadata"]["source"] for p in pages))
    result = f"### Evaluation Matrix (chunk_size={int(chunk_size)})\n\n"
    result += f"{len(golden)} golden questions across {n_papers} papers\n\n"
    result += "| Chunker | VectorDB | Chunks | Recall@5 | MRR | Index (ms) | Query (ms) |\n"
    result += "|---------|----------|--------|----------|-----|-----------|------------|\n"

    best = None
    for r in rows:
        result += (
            f"| {r.chunker} | {r.store} | {r.n_chunks} | "
            f"{r.recall_at_5:.0%} | {r.mrr:.3f} | "
            f"{r.index_ms:.1f} | {r.query_ms:.1f} |\n"
        )
        if best is None or r.recall_at_5 > best.recall_at_5:
            best = r

    if best:
        result += f"\n**Best combo:** {best.chunker} + {best.store} (Recall@5 = {best.recall_at_5:.0%})\n"
    result += "\nTry changing chunk_size and rerun to see the impact.\n"
    return result


# ── Tab 6: RAG Q&A ──


def run_rag(question, chunker_display, store_display, k, use_rerank):
    if not question.strip():
        return "Please enter a question.", ""

    pages = get_pages()
    cname = CHUNKER_DISPLAY[chunker_display]
    sname = STORE_DISPLAY[store_display]
    # Winning recipe: section@1200 chunks + nomic embeddings (the default embedder)
    # + retrieve-20 → cross-encoder rerank → top-k.
    chunks, _ = chunk_pages(cname, pages, chunk_size=1200)
    embeddings = embed_texts([c["text"] for c in chunks])
    store = build_store(sname, dim=embeddings.shape[1], collection=f"ui-rag-{sname}")
    store.add(chunks, embeddings)

    retrieve_k = 20 if use_rerank else int(k)
    hits = store.search(embed_query(question), k=retrieve_k)
    if use_rerank and hits:
        from rag_lab.rerank import get_reranker

        hits = get_reranker().rerank(question, hits, top_n=int(k))

    pipe = "nomic → retrieve 20 → rerank → top-" + str(int(k)) if use_rerank else f"nomic → top-{int(k)}"
    retrieval_md = f"### Retrieved {len(hits)} chunks\n\n"
    retrieval_md += f"Chunker: **{chunker_display}@1200** | Store: **{store_display}** | Pipeline: **{pipe}** | Indexed: {len(chunks)} chunks\n\n"

    retrieval_md += "*`score` = nomic cosine similarity (0–1). Each result shows the **complete** chunk sent to the LLM.*\n\n"

    context_parts: list[str] = []
    for i, h in enumerate(hits):
        source = h["metadata"].get("source", "").split("/")[-1]
        section = h["metadata"].get("section", "")
        score = h.get("score", 0)
        rr = f" | rerank {h['rerank_score']:.2f}" if "rerank_score" in h else ""
        full_text = h["text"].strip()
        label = source + (f" § {section}" if section else "")
        # <details> lets the full chunk be inspected without flooding the view.
        retrieval_md += (
            f"<details><summary><strong>{i+1}.</strong> "
            f"(score: {score:.4f}{rr} | {label} | {len(full_text)} chars)</summary>\n\n"
            f"{full_text}\n\n</details>\n\n"
        )
        context_parts.append(h["text"])

    context = "\n\n---\n\n".join(context_parts)
    user_msg = USER_TEMPLATE.format(context=context, question=question)
    prompt_display = f"System: {SYSTEM_MSG}\n\nUser: {user_msg}"

    # Show the full prompt verbatim — this is exactly what the LLM was grounded on.
    prompt_md = (
        f"### Prompt for LLM ({len(prompt_display)} chars)\n\n"
        f"<details><summary>Show the complete prompt sent to the model</summary>\n\n"
        f"```\n{prompt_display}\n```\n\n</details>\n"
    )

    try:
        answer = generate(question, context)
    except Exception as e:
        prompt_md += f"\n*LLM error: {e}*\n"
        return retrieval_md, prompt_md

    if answer is None:
        prompt_md += "\n*Set `OPENAI_API_KEY` in `.env` to enable LLM generation.*\n"
    else:
        prompt_md += f"\n### LLM Answer\n\n{answer}\n"

    return retrieval_md, prompt_md


# ── Tab 7: Chunking Diagnostics ──


def _parse_sizes(s: str) -> list[int]:
    sizes: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if part.isdigit():
            v = int(part)
            if v not in sizes:
                sizes.append(v)
    return sizes or [400, 800, 1200]


def _cell_label(row) -> str:
    return f"{row.chunker}@{row.chunk_size}"


def _diagnostics_dataframe(rows) -> pd.DataFrame:
    records = []
    for r in rows:
        i, rt, j = r.intrinsic, r.retrieval, r.judge
        prec = j.context_precision_at_k if j else None
        records.append({
            "Cell": _cell_label(r),
            "Chunks": i.count,
            "Avg chars": round(i.avg_chars),
            "Avg tokens": round(i.avg_tokens),
            f"% > {TOKEN_LIMIT} tok": round(i.pct_over_limit, 1),
            "Recall@k": round(rt.recall_at_k, 2),
            "MRR": round(rt.mrr, 3),
            "Top-1 score": round(rt.mean_top1_score, 3),
            "Top-k score": round(rt.mean_topk_score, 3),
            "Dead %": round(rt.dead_chunk_pct, 1),
            "Redundancy": round(i.adjacent_redundancy, 3),
            "Precision@k": "n/a" if prec is None else round(prec, 2),
        })
    return pd.DataFrame(records)


def _scores_long(rows) -> pd.DataFrame:
    records = []
    for r in rows:
        records.append({"label": _cell_label(r), "metric": "Top-1", "value": round(r.retrieval.mean_top1_score, 3)})
        records.append({"label": _cell_label(r), "metric": "Top-k", "value": round(r.retrieval.mean_topk_score, 3)})
    return pd.DataFrame(records)


def _trunc_long(rows) -> pd.DataFrame:
    return pd.DataFrame([
        {"label": _cell_label(r), "pct_over_limit": round(r.intrinsic.pct_over_limit, 1)} for r in rows
    ])


def _precision_long(rows) -> pd.DataFrame:
    records = [
        {"label": _cell_label(r), "precision": round(r.judge.context_precision_at_k, 3)}
        for r in rows
        if r.judge and r.judge.context_precision_at_k is not None
    ]
    # gr.BarPlot needs a non-empty frame with the right columns even when judge is off.
    return pd.DataFrame(records) if records else pd.DataFrame({"label": [], "precision": []})


def _diagnostics_summary(rows) -> str:
    if not rows:
        return "No results."
    best_score = max(rows, key=lambda r: r.retrieval.mean_topk_score)
    best_recall = max(rows, key=lambda r: r.retrieval.recall_at_k)
    worst_trunc = max(rows, key=lambda r: r.intrinsic.pct_over_limit)
    md = "### Readout\n\n"
    md += f"- **Highest similarity scores:** `{_cell_label(best_score)}` (mean top-k {best_score.retrieval.mean_topk_score:.3f})\n"
    md += f"- **Best recall@k:** `{_cell_label(best_recall)}` ({best_recall.retrieval.recall_at_k:.0%})\n"
    md += (
        f"- **Worst truncation:** `{_cell_label(worst_trunc)}` — "
        f"{worst_trunc.intrinsic.pct_over_limit:.0f}% of chunks exceed {TOKEN_LIMIT} tokens "
        f"(their tails are silently dropped at embed time → low scores). See RAG_LESSONS.md Lesson 6.\n"
    )
    judged = [r for r in rows if r.judge and r.judge.context_precision_at_k is not None]
    if judged:
        best_prec = max(judged, key=lambda r: r.judge.context_precision_at_k)
        md += f"- **Best LLM-judged context precision:** `{_cell_label(best_prec)}` ({best_prec.judge.context_precision_at_k:.0%} of retrieved chunks relevant)\n"
    else:
        md += "- **Context precision (LLM judge):** not run — enable the checkbox (needs `OPENAI_API_KEY`).\n"
    md += (
        "\n*Low top-k scores + high truncation % point at chunking, not the vector DB. "
        "High dead-chunk % means most chunks are never retrieved — wasted index.*"
    )
    return md


def run_chunking_diagnostics(chunk_sizes_str, top_k, use_judge):
    pages = get_pages()
    golden = get_golden()
    sizes = _parse_sizes(chunk_sizes_str)
    rows = run_sweep(pages, golden, chunk_sizes=sizes, k=int(top_k), use_judge=bool(use_judge))
    return (
        _diagnostics_dataframe(rows),
        _scores_long(rows),
        _trunc_long(rows),
        _precision_long(rows),
        _diagnostics_summary(rows),
    )


# ── Tab 8: Vector DB Browser ──


def _collection_choices() -> list[str]:
    return [c["name"] for c in list_collections()]


def refresh_vectordb() -> tuple:
    """Summarize what's persisted on disk; refresh the collection dropdown."""
    cols = list_collections()
    if not cols:
        md = (
            f"**No persisted collections yet.** DB path: `{DB_DIR}`\n\n"
            "Click **Build / Rebuild Persistent DB** to embed all papers once and store them."
        )
        return md, gr.update(choices=[], value=None)

    md = f"### Persisted collections — `{DB_DIR}`\n\n"
    md += "| Collection | Vectors | Dim |\n|---|---|---|\n"
    for c in cols:
        md += f"| {c['name']} | {c['count']} | {c['dim']} |\n"
    names = [c["name"] for c in cols]
    return md, gr.update(choices=names, value=names[0])


def build_vectordb(rebuild: bool) -> tuple:
    summary = build_persistent_db(rebuild=rebuild)
    total = sum(summary.values())
    status = f"✅ Built {len(summary)} collections, {total} vectors total ({'rebuilt' if rebuild else 'skipped existing'})."
    md, dd = refresh_vectordb()
    return status, md, dd


def browse_collection(name: str, limit: int):
    """Return a table of persisted rows for one collection."""
    if not name:
        return "Select a collection.", []
    rows = get_records(name, limit=int(limit))
    headers = ["ID", "Source", "Page", "Section", "Chars", "Text preview", "‖vec‖", "Embedding[:6]"]
    table = []
    for r in rows:
        m = r["metadata"]
        vec = r["embedding"]
        source = str(m.get("source", "")).split("/")[-1]
        norm = f"{float(np.linalg.norm(vec)):.3f}" if len(vec) else "—"
        preview6 = ", ".join(f"{x:.3f}" for x in vec[:6]) if len(vec) else "—"
        table.append([
            r["id"],
            source,
            m.get("page", ""),
            m.get("section", ""),
            len(r["text"]),
            r["text"][:120].replace("\n", " "),
            norm,
            f"[{preview6}, …]",
        ])
    info = f"### `{name}` — showing {len(table)} of this collection's rows\n\nEach row is one persisted chunk: its metadata and 768-dim embedding (shown as norm + first 6 dims)."
    return info, gr.update(headers=headers, value=table)


# ── Build the UI ──


def build_app():
    paper_files = sorted(f for f in os.listdir(PAPERS_DIR) if f.endswith(".pdf"))
    chunker_choices = list(CHUNKER_DISPLAY.keys())
    store_choices = list(STORE_DISPLAY.keys())

    with gr.Blocks(title="RAG Chunking Lab") as app:
        gr.Markdown("# RAG Chunking Lab\nInteractive comparison of chunking strategies and vector databases")

        with gr.Tab("Page Visualizer"):
            gr.Markdown(
                "See how each chunker splits a real PDF page. **Each color = one chunk.** "
                "Click any image to zoom. Adjust chunk size and overlap to see boundaries shift."
            )
            with gr.Row():
                viz_paper = gr.Dropdown(choices=paper_files, value=paper_files[0], label="Paper")
                viz_page = gr.Slider(0, 20, value=0, step=1, label="Page Number")
                viz_size = gr.Slider(200, 2000, value=800, step=100, label="Chunk Size (chars)")
                viz_overlap = gr.Slider(0, 200, value=80, step=10, label="Overlap (chars)")
            viz_btn = gr.Button("Visualize All Chunkers", variant="primary")
            gr.Markdown("*Semantic chunker embeds sentences during chunking — may take a few seconds.*")
            viz_gallery = gr.Gallery(label="Chunk Boundaries by Chunker", columns=2, height=800, object_fit="contain")
            viz_btn.click(run_page_visualizer, [viz_paper, viz_page, viz_size, viz_overlap], [viz_gallery])

        with gr.Tab("Chunking Explorer"):
            gr.Markdown("Explore how each chunker breaks down the same papers. Adjust chunk size and overlap.")
            with gr.Row():
                chunker_dd = gr.Dropdown(choices=chunker_choices, value="Recursive", label="Chunker")
                size_slider = gr.Slider(200, 2000, value=800, step=100, label="Chunk Size (chars)")
                overlap_slider = gr.Slider(0, 200, value=80, step=10, label="Overlap (chars)")
            explore_btn = gr.Button("Run Chunker", variant="primary")
            stats_out = gr.Markdown()
            chunks_out = gr.HTML()
            explore_btn.click(run_chunking_explorer, [chunker_dd, size_slider, overlap_slider], [stats_out, chunks_out])

        with gr.Tab("Chunking Comparison"):
            gr.Markdown("Compare all 4 chunking methods side by side on the same corpus.")
            with gr.Row():
                compare_size = gr.Slider(200, 2000, value=800, step=100, label="Chunk Size (chars)")
                compare_overlap = gr.Slider(0, 200, value=80, step=10, label="Overlap (chars)")
            compare_btn = gr.Button("Compare All Chunkers", variant="primary")
            gr.Markdown("*Includes Semantic chunker — takes ~45s.*")
            compare_out = gr.Markdown()
            compare_btn.click(run_chunking_comparison, [compare_size, compare_overlap], [compare_out])

        with gr.Tab("Vector DB Comparison"):
            gr.Markdown(
                "Same chunks indexed into FAISS, Qdrant, and Chroma. Compare latency, Recall@5, and MRR.\n\n"
                "**Recall@5** — *Did we find the answer somewhere in the top 5?* (1.0 = yes, 0.0 = missed it)\n\n"
                "**MRR** — *How high did the right answer rank?* (1.0 = first result, 0.5 = second, 0.33 = third)"
            )
            with gr.Row():
                vdb_query = gr.Textbox(value="What is multi-head attention?", label="Search Query")
                vdb_chunker = gr.Dropdown(choices=chunker_choices, value="Recursive", label="Chunker")
                vdb_chunk_size = gr.Slider(200, 2000, value=800, step=100, label="Chunk Size (chars)")
                vdb_overlap = gr.Slider(0, 200, value=80, step=10, label="Overlap (chars)")
            vdb_btn = gr.Button("Compare Vector DBs", variant="primary")
            vdb_out = gr.Markdown()
            vdb_btn.click(run_vectordb_comparison, [vdb_query, vdb_chunker, vdb_chunk_size, vdb_overlap], [vdb_out])

        with gr.Tab("Evaluation Matrix"):
            gr.Markdown(
                "Full Recall@5 and MRR across every chunker × vector DB combination.\n\n"
                "**Recall@5** — *Did we find the answer somewhere in the top 5?* (1.0 = yes, 0.0 = missed it)\n\n"
                "**MRR** — *How high did the right answer rank?* (1.0 = first result, 0.5 = second, 0.33 = third)"
            )
            with gr.Row():
                eval_size = gr.Slider(200, 2000, value=800, step=100, label="Chunk Size (chars)")
                eval_overlap = gr.Slider(0, 200, value=80, step=10, label="Overlap (chars)")
            eval_btn = gr.Button("Run Full Evaluation", variant="primary")
            gr.Markdown("*Runs all 12 combinations (4 chunkers × 3 stores) against 20 golden questions. Takes 2-3 minutes (Semantic chunker is the bottleneck).*")
            eval_out = gr.Markdown()
            eval_btn.click(run_evaluation, [eval_size, eval_overlap], [eval_out])

        with gr.Tab("RAG Q&A"):
            gr.Markdown(
                "End-to-end RAG with the **tuned recipe**: nomic embeddings + section@1200 chunks + "
                "cross-encoder reranking. Toggle **Rerank** off to feel the difference."
            )
            with gr.Row():
                rag_chunker = gr.Dropdown(choices=chunker_choices, value="Section-wise", label="Chunker")
                rag_store = gr.Dropdown(choices=store_choices, value="Qdrant", label="Vector Store")
                rag_k = gr.Slider(1, 10, value=3, step=1, label="Top-K (chunks to LLM)")
                rag_rerank = gr.Checkbox(value=True, label="Rerank (retrieve 20 → cross-encoder → top-K)")
            rag_question = gr.Textbox(
                value="What is multi-head attention and how does it work?",
                label="Question",
                lines=2,
            )
            rag_btn = gr.Button("Ask", variant="primary")
            with gr.Row():
                rag_retrieval = gr.Markdown(label="Retrieved Chunks")
                rag_prompt = gr.Markdown(label="LLM Prompt & Answer")
            rag_btn.click(run_rag, [rag_question, rag_chunker, rag_store, rag_k, rag_rerank], [rag_retrieval, rag_prompt])

        with gr.Tab("Chunking Diagnostics"):
            gr.Markdown(
                "**Why is retrieved context low-scoring and irrelevant?** This sweeps every chunker "
                "across chunk sizes and measures three things:\n"
                "- **Intrinsic** — token sizes and the **% of chunks over the embedder's "
                f"{TOKEN_LIMIT}-token limit** (their tails are silently dropped at embed time → "
                "*RAG_LESSONS.md Lesson 6*).\n"
                "- **Retrieval** — recall@k, MRR, the cosine **score distribution** (the 'low scores' "
                "symptom), and **dead-chunk %** (chunks never retrieved).\n"
                "- **Relevance** — optional **LLM-as-judge** context precision@k (RAGAS-style), the "
                "direct measure of irrelevant context (*keyword recall is brittle — Lesson 7*)."
            )
            with gr.Row():
                diag_sizes = gr.Textbox(value="400,800,1200", label="Chunk sizes (comma-separated chars)")
                diag_k = gr.Slider(1, 10, value=5, step=1, label="Top-K")
                diag_judge = gr.Checkbox(value=False, label="LLM-as-judge (gpt-4o, uses API quota)")
            diag_btn = gr.Button("Run Diagnostics", variant="primary")
            gr.Markdown(
                "*Runs chunkers × sizes against the 20 golden questions on FAISS. Takes a few minutes "
                "(the Semantic chunker embeds during chunking, multiplied by each size). LLM-judge adds "
                "~20 × K × cells gpt-4o calls.*"
            )
            diag_summary = gr.Markdown()
            diag_table = gr.Dataframe(label="Per-(chunker, size) diagnostics", wrap=True)
            diag_scores = gr.BarPlot(
                x="label", y="value", color="metric",
                title="Cosine similarity scores (mean top-1 vs top-k) — higher is better",
                x_title="chunker@size", y_title="cosine score", x_label_angle=-45,
            )
            diag_trunc = gr.BarPlot(
                x="label", y="pct_over_limit",
                title=f"% of chunks exceeding {TOKEN_LIMIT} tokens (truncation risk) — lower is better",
                x_title="chunker@size", y_title="% truncated", x_label_angle=-45,
            )
            diag_prec = gr.BarPlot(
                x="label", y="precision",
                title="LLM-judged context precision@k (relevant chunks / k) — higher is better",
                x_title="chunker@size", y_title="precision", x_label_angle=-45,
            )
            diag_btn.click(
                run_chunking_diagnostics,
                [diag_sizes, diag_k, diag_judge],
                [diag_table, diag_scores, diag_trunc, diag_prec, diag_summary],
            )

        with gr.Tab("Vector DB Browser"):
            gr.Markdown(
                "Browse the **persistent** Chroma database on disk (`vector_db/`). Unlike the other "
                "tabs — which embed on the fly into ephemeral stores — this is embedded **once** and "
                "stored statically. One collection per chunker; each row is a persisted chunk with its "
                "metadata and 768-dim embedding."
            )
            with gr.Row():
                vbrowse_build = gr.Button("Build / Rebuild Persistent DB", variant="primary")
                vbrowse_rebuild = gr.Checkbox(value=False, label="Recompute existing (else skip built collections)")
            vbrowse_status = gr.Markdown()
            vbrowse_summary = gr.Markdown()
            with gr.Row():
                vbrowse_collection = gr.Dropdown(choices=_collection_choices(), label="Collection")
                vbrowse_limit = gr.Slider(10, 200, value=50, step=10, label="Rows to show")
            vbrowse_view = gr.Button("View Collection", variant="secondary")
            vbrowse_info = gr.Markdown()
            vbrowse_table = gr.Dataframe(wrap=True, label="Persisted vectors")

            vbrowse_build.click(build_vectordb, [vbrowse_rebuild], [vbrowse_status, vbrowse_summary, vbrowse_collection])
            vbrowse_view.click(browse_collection, [vbrowse_collection, vbrowse_limit], [vbrowse_info, vbrowse_table])
            app.load(refresh_vectordb, None, [vbrowse_summary, vbrowse_collection])

    return app


if __name__ == "__main__":
    build_app().launch(theme=gr.themes.Soft())
