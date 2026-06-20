# Retriever-Efficiency Experiments

Goal: raise retrieval effectiveness on the 4-paper corpus + **66-question** golden set.
Method: **change one layer at a time** from a fixed baseline so each score move is attributable.
(Golden set expanded 20→66, balanced across papers, every evidence phrase verified verbatim → EvFnd% now 100%.)

**Fixed baseline:** parser=`pypdf`, chunker=`recursive`, chunk_size=`800`, embed=`all-mpnet-base-v2`, k=5.

## Metric glossary
- **Recall@5** — % of questions whose evidence appears in the top-5 chunks. (Substring match — brittle, Lesson 7.)
- **MRR** — mean reciprocal rank of the first evidence-bearing chunk (1.0 = rank 1).
- **Top-1 / Top-5** — mean cosine score of retrieved chunks. *Comparable only when the embedding model is fixed.*
- **Oracle** — ceiling: cosine(question, chunk that actually contains the evidence). Isolates the embedding model from retrieval. Low oracle ⇒ embedding/chunking is the gap.
- **EvFnd%** — % of questions whose evidence exists in *any* chunk (100 = parser/chunker lost nothing).
- **Dead%** — % of chunks never retrieved by any query (lower = less wasted index).

---

## Experiment 1 — Parser  (pypdf vs pymupdf vs pdfplumber)
Run: `python -m rag_lab.bench parser`

| Parser     | Chars  | Chunks | Recall@5 | MRR   | Top-1 | Top-5 | Oracle | EvFnd% | Dead% |
|------------|--------|--------|----------|-------|-------|-------|--------|--------|-------|
| pypdf      | 210997 | 509    | 0.55     | 0.442 | 0.571 | 0.516 | 0.447  | 90     | 88.0  |
| pymupdf    | 210492 | 503    | 0.55     | 0.442 | 0.572 | 0.514 | 0.444  | 90     | 87.7  |
| pdfplumber | 196010 | 470    | 0.50     | 0.402 | 0.532 | 0.475 | 0.381  | 85     | 85.3  |

**Findings**
- **Parser is not the gap.** pypdf ≈ pymupdf on every metric.
- **pdfplumber is lossy** — dropped ~7% of text, lost one question's evidence entirely (EvFnd 90→85), lower recall/oracle. Avoid it here. (Lesson 8.)
- **Oracle caps at ~0.45** even with the best parser. That ceiling is set by the *embedding model*, not parsing → the gap lives downstream.

**Decision:** keep pypdf. Move to the embedding-model layer.

---

## Experiment 2 — Chunker × size, under mpnet vs nomic
Run: `python -m rag_lab.bench chunker --embedder mpnet --no-semantic`  (and `--embedder nomic`)
Held fixed: pypdf, k=5, 66 golden Qs. Semantic excluded (slow). Score columns comparable *within* an embedder only.

### Under mpnet (current default)
| Cell            | Chunks | Recall@5 | MRR   | Top-1 | Top-5 | Oracle | Dead% |
|-----------------|--------|----------|-------|-------|-------|--------|-------|
| recursive@400   | 974    | 0.64     | 0.484 | 0.591 | 0.534 | 0.518  | 80.4  |
| recursive@800   | 509    | 0.65     | 0.476 | 0.551 | 0.494 | 0.473  | 70.9  |
| recursive@1200  | 351    | 0.71     | 0.462 | 0.521 | 0.468 | 0.454  | 61.3  |
| character@*     | 55     | 0.88     | 0.670 | 0.421 | 0.358 | 0.385  | 23.6  |
| section@400     | 540    | 0.71     | 0.467 | 0.541 | 0.490 | 0.475  | 70.6  |
| section@800     | 275    | 0.76     | 0.564 | 0.514 | 0.458 | 0.456  | 57.8  |
| section@1200    | 177    | 0.85     | 0.651 | 0.472 | 0.420 | 0.439  | 43.5  |

### Under nomic
| Cell            | Chunks | Recall@5 | MRR   | Top-1 | Top-5 | Oracle | Dead% |
|-----------------|--------|----------|-------|-------|-------|--------|-------|
| recursive@400   | 974    | 0.82     | 0.627 | 0.764 | 0.736 | 0.744  | 79.5  |
| recursive@800   | 509    | 0.83     | 0.657 | 0.751 | 0.722 | 0.737  | 69.0  |
| recursive@1200  | 351    | 0.86     | 0.700 | 0.743 | 0.713 | 0.728  | 61.0  |
| character@*     | 55     | 0.91     | 0.737 | 0.697 | 0.660 | 0.684  | 18.2  |
| section@400     | 540    | 0.88     | 0.551 | 0.758 | 0.727 | 0.735  | 67.0  |
| section@800     | 275    | 0.88     | 0.618 | 0.750 | 0.717 | 0.729  | 51.3  |
| section@1200    | 177    | 0.88     | 0.736 | 0.735 | 0.704 | 0.723  | 41.8  |

**Findings**
- **nomic lifts every cell, uniformly.** Oracle jumps ~0.45 → ~0.73; recall +0.10–0.17 per cell. The embedder and the chunker are **largely independent levers** — the chunker ranking barely changes between embedders.
- **nomic is robust to chunk size; mpnet is not.** Under mpnet, bigger chunks raise recall but *crater* cosine (dilution: top-1 0.59→0.52). Under nomic the score stays high (0.76→0.74) — its training tolerates larger chunks, so you get recall *without* paying in score.
- **"Best by recall" = character, but it's a trap.** character makes only 55 giant chunks → evidence is almost always inside *some* retrieved chunk (recall 0.88–0.91, dead% ~20) but each chunk dumps mostly-irrelevant text into the LLM. This is the user's original "irrelevant context" complaint — recall alone rewards the worst chunker for precision.
- **Best balanced chunker: `section@1200`** (or `recursive@1200`). Under nomic: recall 0.88, MRR 0.736, oracle 0.723, with tight 177 chunks — high recall *and* high precision.

**Decision:** chunker = **section@1200**; embedder = **nomic**. Together: recall 0.88, oracle 0.72 — vs the original mpnet/recursive@800 baseline of recall 0.65, oracle 0.47.

---

## Experiment 3 — Embedding model
Run: `python -m rag_lab.bench embed`   (held fixed: pypdf, recursive@800, k=5)
Cosine is NOT comparable across models — judged on recall / MRR / oracle.

### Final (66-question golden set)
| Model         | Dim  | Recall@5 | MRR   | Top-1 | Top-5 | Oracle | EvFnd% | Dead% |
|---------------|------|----------|-------|-------|-------|--------|--------|-------|
| mpnet (base)  | 768  | 0.65     | 0.476 | 0.551 | 0.494 | 0.473  | 100    | 70.9  |
| bge-base      | 768  | **0.85** | 0.633 | 0.688 | 0.657 | 0.668  | 100    | 70.5  |
| bge-large     | 1024 | **0.85** | 0.636 | 0.734 | 0.703 | 0.711  | 100    | 68.6  |
| nomic         | 768  | 0.83     | **0.657** | 0.751 | 0.722 | **0.737** | 100 | 69.0 |
| openai-small  | 1536 | 0.79     | 0.592 | 0.586 | 0.548 | 0.555  | 100    | 68.8  |

_(20-question run, superseded: same ordering, but models tied at 0.75 recall and EvFnd was 90%.)_

**Findings**
- **The embedding model IS the lever.** Best models lift recall 0.65 → **0.85** (+20 pts) over mpnet, and oracle 0.47 → 0.74. Confirms the Exp 1 prediction (gap is downstream of parsing).
- **Best overall: `nomic`** — top MRR (0.657) and oracle (0.737), 768d, **local/free**. `bge-large` is a near-tie (best recall 0.85, oracle 0.711). Either is a strong default.
- **Dimension is not the driver.** bge-base (768d) beats openai-small (1536d) on every metric; bge-large (1024d) barely edges bge-base. Training quality > dimension — confirmed.
- **openai-small underperformed the top local models** here (oracle 0.555 vs nomic 0.737). Hosted ≠ better for this corpus.
- **The bigger golden set mattered:** at 20 Qs models tied at 0.75 recall (EvFnd 90% cap); at 66 Qs with EvFnd 100% the recall ceiling lifted to 0.85 and the models separated (mpnet clearly worst). Dead% fell ~88→70% only because more queries touch more chunks — a query-count artifact, not a model effect.

**Decision:** switch default embedder to **nomic-embed-text-v1.5** (best local; bge-large the close alternative). Re-run Exp 2 (chunker) under the new embedder to confirm the best chunker still holds.

---

## Experiment 4 — LLM-judge context precision
Run: `python -m rag_lab.bench judge`   (gpt-4o, first 20 of 66 Qs, k=5)
Precision@k = fraction of retrieved chunks gpt-4o judges *relevant* — substring-free, the direct measure of "irrelevant context."

| Config                 | Recall@5 | MRR   | Oracle | Precision@k |
|------------------------|----------|-------|--------|-------------|
| mpnet+recursive@800    | 0.65     | 0.476 | 0.473  | **0.200**   |
| nomic+recursive@800    | 0.83     | 0.657 | 0.737  | 0.340       |
| nomic+section@1200     | 0.86     | 0.735 | 0.723  | **0.370**   |
| nomic+character@800    | 0.91     | 0.737 | 0.684  | 0.320       |

**Findings**
- **The original complaint, quantified:** the mpnet baseline had **0.20** context precision — 4 of every 5 retrieved chunks were irrelevant. This is the "irrelevant context" symptom, measured without any substring dependence.
- **The embedder upgrade alone nearly doubled precision** (0.20 → 0.34): the better model retrieves genuinely more relevant chunks, not just better keyword matches.
- **`nomic+section@1200` is best on precision (0.37)** *and* recall/MRR — the winner holds up under the LLM judge, not just keyword metrics.
- **The character "trap" is confirmed:** highest recall (0.91) but *lower* precision (0.32) than section@1200 — it wins recall by flooding the LLM with big, low-relevance chunks. Recall rewarded the worst chunker; precision exposes it.
- **Honest ceiling:** even the best config is 0.37. Much of that is structural — most questions have only ~1–2 truly relevant chunks in the corpus, so precision@5 is inherently capped near ~0.4. Real remaining headroom: **reranking** and **lower k** (pass fewer, better chunks to the LLM).

## Experiment 5 — Reranking (cross-encoder second stage)
Run: `python -m rag_lab.bench rerank`   (nomic + section@1200, retrieve_k=20, cross-encoder/ms-marco-MiniLM-L-6-v2)
Recall/MRR over all 66 Qs; Precision@k = gpt-4o context precision over first 20.

| Variant       | Recall | MRR   | Precision@k |
|---------------|--------|-------|-------------|
| plain@5       | 0.86   | 0.745 | 0.410       |
| plain@3       | 0.85   | 0.742 | 0.500       |
| rerank(20→5)  | **0.95** | 0.808 | 0.410     |
| rerank(20→3)  | 0.89   | 0.801 | **0.583**   |

**Findings**
- **Reranking raises recall too** (0.86 → 0.95 at k=5) — *correcting an earlier claim.* It pulls from a 20-candidate pool, so answers the bi-encoder buried at ranks 6–20 get surfaced. The true ceiling is plain retrieval @ retrieve_k, not @ final_k.
- **`rerank(20→3)` is the winner — strictly better than plain@5 on all three metrics:** recall 0.89 > 0.86, MRR 0.801 > 0.745, precision **0.583 > 0.410**. The "retrieve wide, rerank, pass fewer" play delivers more relevant context *and* finds more answers.
- **At k=5 precision is structurally capped (~0.41).** Most questions have only ~2 relevant chunks, so precision@5 maxes near 0.4 no matter what — which is why rerank(20→5) didn't beat plain@5 on precision despite much better recall/MRR. **Lowering k is what unlocks precision** (plain@3 already 0.50; rerank@3 0.583).

**Decision:** retrieve top-20 → cross-encoder rerank → pass top-3 to the LLM.

## Experiment 6 — Hybrid retrieval (BM25 + dense, RRF)
Run: `python -m rag_lab.bench hybrid`   (nomic + section@1200, retrieve_k=20, final_k=3)
All five variants at the **same final_k=3** so recall/MRR/precision are directly comparable. Precision@k = gpt-4o context precision over first 20 Qs.

**Motivation (from a miss diagnosis):** at the shipped `dense+rerank` config, 7/66 questions still miss at top-3. **All 7 are short exact tokens** — `label smoothing`, `FAISS`, `top-K`, `recall`, `gpt-3.5`, `redundant`, `exponentially decaying`. Of those, 5 were *in* the dense candidate pool but the reranker buried them, and 2 the dense retriever never surfaced. Exact-token recall is BM25's home turf → test lexical+dense fusion. Fusion is **Reciprocal Rank Fusion** (rank-based, not score-addition — cosine ∈ [0,1] and BM25 ∈ [0,30+] aren't on the same scale; RRF fuses by rank so neither dominates).

| Variant         | Recall   | MRR       | Precision@k |
|-----------------|----------|-----------|-------------|
| dense           | 0.85     | 0.742     | 0.483       |
| dense+rerank ¹  | 0.89     | 0.801     | **0.583**   |
| bm25 only       | 0.80     | 0.730     | 0.500       |
| hybrid (RRF)    | **0.91** | 0.740     | 0.517       |
| hybrid+rerank   | **0.91** | **0.808** | 0.567       |

¹ the previously-shipped default.

**Findings**
- **BM25 alone is the *worst* retriever (recall 0.80)** — it can't paraphrase. But **fused** with dense it lifts recall **0.89 → 0.91**, recovering the exact-token misses the bi-encoder couldn't surface. The two retrievers fail in opposite ways; fusion banks both.
- **`hybrid+rerank` is the best overall:** top recall (0.91) and top MRR (0.808). Hybrid raises the candidate-pool ceiling (recall); the cross-encoder still sharpens ordering (MRR 0.740 → 0.808).
- **Precision dipped within noise** (0.583 → 0.567 on 20 Qs ≈ one chunk). So hybrid buys **+2pt recall for ~flat precision** — a real but modest win.
- **The win is bounded by the reranker, not retrieval.** 5 of the 7 residual misses were already in the pool — the small local MS-MARCO cross-encoder is mis-ordering them. That points to the reranker as the next lever (Experiment 7).

**Decision:** adopt **hybrid (RRF) retrieval**; whether to pair it with the local cross-encoder or a stronger reranker is settled in Experiment 7.

## Experiment 7 — Reranker comparison (local cross-encoder vs Cohere)
Run: `python -m rag_lab.bench reranker`   (hybrid RRF retrieval held fixed, only the reranker varies)
Same hybrid candidate pool for every row, so differences are purely the reranker. Precision@k = gpt-4o context precision over first 20 Qs.

**Motivation:** Experiment 6 showed the residual misses were *in* the candidate pool but mis-ordered — the bound was the reranker, not retrieval. The shipped reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is tiny (6 layers) and trained on MS-MARCO web-search passages, out of domain for dense academic prose. Test a stronger hosted reranker (Cohere `rerank-v3.5`).

| Reranker              | Recall   | MRR       | Precision@k |
|-----------------------|----------|-----------|-------------|
| none (hybrid RRF)     | 0.91     | 0.740     | 0.517       |
| cross-encoder (local) | 0.91     | 0.808     | 0.567       |
| **cohere rerank-v3.5**| **0.94** | **0.846** | 0.550       |

**Findings**
- **Cohere wins the ranking metrics decisively:** recall **0.91 → 0.94** and MRR **0.808 → 0.846**. It pulls the exact-token answers the local cross-encoder buried (Exp 6 diagnosis) into the top-3. The reranker *was* the bound — a better one moved it.
- **Precision is flat** (0.567 → 0.550, within noise on 20 Qs). The gain is in finding & ordering answers, not in filtering irrelevant context (already structurally capped ~0.55).
- **Operational caveat:** Cohere is a hosted call per query; a trial key is rate-limited (~10 rerank req/min → `TooManyRequestsError` on a batch). The `CohereReranker` retries on 429 with exponential backoff, so interactive single-query use is fine and batch benchmarks just run slower.

**Decision:** Cohere `rerank-v3.5` is the **benchmarked best** recipe (nomic + section@1200 + hybrid RRF + Cohere rerank → top-3: recall 0.94, MRR 0.846, precision 0.55). **Not shipped to the live pipeline yet** — kept as a CLI-selectable option to avoid adding a hosted, rate-limited dependency to the default path. Live default remains dense + local cross-encoder (Exp 5).

### Full journey (baseline → benchmarked best)
| Metric | mpnet + recursive@800, plain@5 | nomic + section@1200 + hybrid + Cohere rerank → top-3 |
|--------|--------------------------------|------------------------------------------------------|
| Recall | 0.65 | **0.94** |
| MRR | 0.476 | **0.846** |
| Context precision | 0.20 | **0.55** |

## Experiment 8 — Answer quality (RAGAS-style, end-to-end)
Run: `python -m rag_lab.bench answers`   (retrieve → generate with gpt-4o → grade the answer; first 20 of 66 Qs)
Every prior experiment graded *retrieval* (did we fetch the right chunks?). This grades the **generated answer** — the thing that actually matters — with two RAGAS metrics:
- **Faithfulness** — fraction of the answer's atomic claims supported by the retrieved context (catches hallucination).
- **Correctness** — answer judged against the golden evidence: correct / partial / incorrect → 1.0 / 0.5 / 0.0.

| Recipe                          | Faithfulness | Correctness |
|---------------------------------|--------------|-------------|
| default (dense + cross-encoder) | 0.983        | 0.900       |
| best (hybrid + Cohere rerank)   | 0.975        | 0.900       |

**Findings**
- **Retrieval gains did NOT translate into better answers.** Despite recall 0.89 → 0.94 and MRR 0.808 → 0.846 (Exp 6–7), the two recipes produce **identical** answer quality (correctness 0.90, faithfulness ~0.98). Once retrieval is "good enough," moving a chunk from rank 4 → 2 doesn't change what gpt-4o answers — the top-3 context already contains enough.
- **Generation is excellent and grounded.** Faithfulness ~0.98 ⇒ almost no hallucination; the model sticks to the retrieved context.
- **This is the evidence behind not shipping Cohere.** Same answers ⇒ a hosted, rate-limited reranker dependency buys nothing at the answer level. The retrieval metrics were over-indexing on differences the generator is robust to.
- **The remaining gap is generation/question-level, not retrieval.** ~10% of answers are partial/incorrect *with* good context — the next lever is error analysis on those specific questions, not more retrieval tuning.

**Lesson:** retrieval metrics are a *proxy*. They can improve substantially while end-to-end answer quality stays flat. Always close the loop with an answer-level metric before declaring a retrieval change a win.

### Error analysis — the residual ~12%
Inspected every partial/incorrect answer in the first 20 (default recipe), checking whether the evidence was in the retrieved top-3 to split *retrieval* failures from *generation* failures:

| Q | Verdict | Evidence in context? | Real cause |
|---|---------|----------------------|------------|
| sinusoidal positional encoding | partial | yes | answer correct, judge docked it for adding learned-embedding detail |
| dropout regularization | partial | yes | answer correct (dropout), docked for also mentioning label smoothing |
| navigable small world (HNSW) | partial | yes | answer literally contains "Navigable Small World", judge wanted it stated more explicitly |
| Natural Questions (RAG SOTA) | incorrect | yes | golden ambiguity — RAG paper claims SOTA on *all four* QA tasks; model named TriviaQA |

- **0 / 4 are retrieval failures** — every failure had the evidence in context. Retrieval is conclusively not the bottleneck.
- **3 / 4 are LLM-judge strictness** — the generation prompt favors synthesis/detail, and the strict correctness rubric penalizes correct-but-verbose answers.
- **1 / 4 is a golden-set artifact** — a question with several valid answers scored against one span.

**Conclusion: the system is at its practical ceiling for this corpus.** The residual gap is measurement (judge rubric + golden ambiguity), not a fixable RAG defect. Pushing the number higher would mean loosening the judge or editing the golden set — optimizing the metric, not the system. Correct call: stop here.

_(Gotcha for one-off scripts: `load_dotenv()` searches upward from the **calling file**, so a script in `/tmp` won't find the repo `.env` — pass the path explicitly. The bench CLI is unaffected; it loads `.env` from the package.)_

## Overall takeaways
1. **Parser** — no lever here; keep pypdf, avoid pdfplumber (lossy).
2. **Embedding model** — the biggest single win: mpnet → nomic lifts recall 0.65→0.83+ and oracle 0.47→0.74. **This is where the leverage was.**
3. **Chunker** — section@1200 (or recursive@1200) is the best *balanced* choice; character "wins" recall only by dumping huge low-precision chunks. Embedder and chunker are independent levers.
4. **Best combo found:** nomic + section@1200 → recall 0.88, oracle 0.72 (baseline mpnet+recursive@800 was 0.65 / 0.47).
5. **Golden set** — expanded 20→66, EvFnd 90%→100%; recall ceiling rose and models separated.
6. **LLM-judge confirms it (substring-free):** context precision 0.20 (baseline) → 0.37 (nomic+section@1200). The character chunker's high recall is a precision trap.
7. **Reranking + lower k seals it:** retrieve-20 → cross-encoder → top-3 gives recall 0.89, MRR 0.80, precision **0.58**.

### Full journey (baseline → final)
| Metric | mpnet + recursive@800, plain@5 | nomic + section@1200 + rerank(20→3) |
|--------|-------------------------------|--------------------------------------|
| Recall | 0.65 | 0.89 |
| MRR | 0.476 | 0.801 |
| Context precision | 0.20 | 0.58 |

Parser was a non-lever; the wins came from **embedding model → chunker → reranking**, in that order of impact.

### Shipped to the default path
The winning recipe is now live (not just in benchmarks):
- **Default embedder = nomic** with correct asymmetric prefixes — [embed/sentence_transformer.py](src/rag_lab/embed/sentence_transformer.py) routes `embed_texts`→passages, `embed_query`→queries through the `Embedder`.
- **Pipeline & RAG Q&A tab** use section@1200 + retrieve-20 → cross-encoder rerank → top-3 ([pipeline.py](src/rag_lab/pipeline.py) `retrieve`, [app.py](app.py) `run_rag`). The RAG tab has a **Rerank** toggle to A/B it live.
- UI now shows nomic cosine ~0.65–0.71 (was ~0.4–0.5 with mpnet). Note: all embedding tabs are slower (nomic on CPU > mpnet).
