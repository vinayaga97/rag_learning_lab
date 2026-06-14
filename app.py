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
from PIL import Image, ImageDraw

from rag_lab.chunkers import character, recursive, section_wise, semantic
from rag_lab.embed.sentence_transformer import embed_query, embed_texts
from rag_lab.eval.golden import load_golden
from rag_lab.eval.metrics import recall_at_k, reciprocal_rank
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


def run_rag(question, chunker_display, store_display, k):
    if not question.strip():
        return "Please enter a question.", ""

    pages = get_pages()
    cname = CHUNKER_DISPLAY[chunker_display]
    sname = STORE_DISPLAY[store_display]
    chunks, _ = chunk_pages(cname, pages)
    embeddings = embed_texts([c["text"] for c in chunks])
    store = build_store(sname, dim=embeddings.shape[1], collection=f"ui-rag-{sname}")
    store.add(chunks, embeddings)

    hits = store.search(embed_query(question), k=int(k))

    retrieval_md = f"### Retrieved {len(hits)} chunks\n\n"
    retrieval_md += f"Chunker: **{chunker_display}** | Store: **{store_display}** | Indexed: {len(chunks)} chunks\n\n"

    context_parts: list[str] = []
    for i, h in enumerate(hits):
        source = h["metadata"].get("source", "").split("/")[-1]
        section = h["metadata"].get("section", "")
        score = h.get("score", 0)
        preview = h["text"].replace("\n", " ")
        label = source + (f" § {section}" if section else "")
        retrieval_md += f"**{i+1}.** (score: {score:.4f} | {label})\n> {preview[:250]}...\n\n"
        context_parts.append(h["text"])

    context = "\n\n---\n\n".join(context_parts)
    user_msg = USER_TEMPLATE.format(context=context, question=question)
    prompt_display = f"System: {SYSTEM_MSG}\n\nUser: {user_msg}"

    prompt_md = f"### Prompt for LLM\n\n```\n{prompt_display[:1500]}"
    if len(prompt_display) > 1500:
        prompt_md += f"\n... ({len(prompt_display) - 1500} more chars)"
    prompt_md += "\n```\n"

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
            gr.Markdown("End-to-end RAG: chunk → embed → retrieve → generate. Pick your combo and ask.")
            with gr.Row():
                rag_chunker = gr.Dropdown(choices=chunker_choices, value="Section-wise", label="Chunker")
                rag_store = gr.Dropdown(choices=store_choices, value="Qdrant", label="Vector Store")
                rag_k = gr.Slider(1, 10, value=5, step=1, label="Top-K")
            rag_question = gr.Textbox(
                value="What is multi-head attention and how does it work?",
                label="Question",
                lines=2,
            )
            rag_btn = gr.Button("Ask", variant="primary")
            with gr.Row():
                rag_retrieval = gr.Markdown(label="Retrieved Chunks")
                rag_prompt = gr.Markdown(label="LLM Prompt & Answer")
            rag_btn.click(run_rag, [rag_question, rag_chunker, rag_store, rag_k], [rag_retrieval, rag_prompt])

    return app


if __name__ == "__main__":
    build_app().launch(theme=gr.themes.Soft())
