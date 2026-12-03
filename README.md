# 🌾 Smart Agri RAG — an irrigation assistant grounded in real agronomy

A retrieval-augmented question answering system for Irish irrigation decisions.
Ask it about evapotranspiration, crop coefficients, effective rainfall, soil
water, or how the underlying forecasting model works, and it answers **only**
from a curated knowledge base with citations, and with a refusal when the
answer isn't in the corpus.

It is connected to [smart-irrigation-ireland](https://github.com/vigneshgunnala/smart-irrigation-ireland),
my MSc thesis model, which forecasts next-day net irrigation requirement for
seven Irish counties. The app has two tabs:

- **Ask a question:** grounded answers with citations, or a refusal.
- **Explain a forecast:** pick a county and a day in 2022–2024. You see the
  thesis model's real forecast, the reasons behind it in millimetres, the cited
  agronomy for each reason, and what actually happened.

![Explain a forecast: Dublin, 18 July 2022, forecast 3.6 mm, irrigate, with reasons and cited sources](docs/forecast.png)

<details>
<summary>Ask a question tab</summary>

![Ask a question: retrieval-only mode answering a question about crop water demand with cited sources](docs/screenshot.png)

</details>

---

## Why this exists

Most RAG demos answer questions about a PDF. This one is built around a
decision someone actually makes: *should I irrigate tomorrow, or wait for the
rain?* The corpus is FAO-56 agronomy, Irish climate context, and the documented
method behind the forecasting model — so the assistant explains the reasoning
behind a recommendation rather than repeating the recommendation.

Four things it does that a minimal RAG demo doesn't:

1. **Explains real model forecasts.** Every forecast for 2022–2024 is broken
   into reasons that add up exactly to the predicted millimetres, and each
   reason is backed by a cited passage.
2. **Refuses out-of-scope questions** instead of hallucinating an answer.
3. **Ships an evaluation harness** that runs with no API key, so the retrieval
   numbers below are reproducible by anyone who clones the repo.
4. **Degrades gracefully** — no LLM key, no FAISS, no GPU? It still runs, in
   retrieval-only mode, and says so.

---

## Results

Measured on 35 questions (29 in-scope, 6 deliberately out-of-scope),
`top_k = 4`, using the dependency-free TF-IDF + SVD backend — the *worst-case*
configuration:

| Metric | Score | What it means |
|---|---|---|
| hit@4 | **1.000** | the correct source document is always in the top 4 passages |
| MRR | **0.853** | the correct passage is usually ranked first |
| answer terms present | **0.828** | the retrieved context contains the key terms the answer needs |
| refusal accuracy | **0.833** | 5 of 6 off-topic questions are refused |

The one miss: "What is the best smartphone to buy?" gets an answer instead of a
refusal, because the TF-IDF fallback matches on generic words. It stays in the
test set on purpose. Dense embeddings (`pip install sentence-transformers`) are
the expected fix; re-run and update the table.

These numbers measure retrieval only. Answer quality with an LLM (for example
RAGAS faithfulness) is not measured yet.

Reproduce with `python -m src.evaluate --top-k 4`.

---

## Architecture

```
       documents (markdown)
                │
       heading-aware chunking          900 chars, 150 overlap, never
                │                      straddling two headings
        embeddings  ──────────────►  sentence-transformers (dense)
                │                      └─ or TF-IDF + SVD fallback
          vector index ────────────►  FAISS IndexFlatIP
                │                      └─ or exact numpy cosine
                │
  question ──► retrieve top-k ──► score threshold ──► in scope?
                                                  │            │
                                              no ─┘            └─ yes
                                               │                   │
                                    refuse honestly      grounded prompt
                                                                   │
                                                    OpenAI / Groq / extractive
                                                                   │
                                                      answer + [1][2] citations
```

Every layer has a fallback, which is the point: the system is useful on a
laptop with no keys and correct on a server with them.

---

## Quick start

```bash
git clone https://github.com/vigneshgunnala/smart-agri-rag.git
cd smart-agri-rag
pip install -r requirements.txt

python -m src.rag                 # builds the index on first run
streamlit run app.py              # the UI
```

Optional, for written answers rather than retrieved passages:

```bash
cp .env.example .env              # then add OPENAI_API_KEY or GROQ_API_KEY
```

As an API:

```bash
uvicorn api:app --reload
curl -X POST localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I turn ET0 into crop demand for potatoes?"}'

curl "localhost:8000/forecast?county=Dublin&day=2022-07-18"
```

---

## Project layout

```
smart-agri-rag/
├── app.py                 Streamlit UI with citations and source expanders
├── api.py                 FastAPI service (/ask, /forecast, /health)
├── src/
│   ├── config.py          all tunables and the system prompt
│   ├── corpus.py          loading and heading-aware chunking
│   ├── embeddings.py      dense backend + TF-IDF fallback
│   ├── vectorstore.py     FAISS backend + numpy fallback, save/load
│   ├── rag.py             retrieve → ground → generate → cite
│   ├── forecast.py        load a forecast, split it into reasons, cite the agronomy
│   └── evaluate.py        hit@k, MRR, refusal accuracy, grounding
├── data/corpus/           the knowledge base (6 documents)
├── data/forecasts/        the thesis model's 2022–2024 forecasts (7,665 county-days)
├── eval/qa_pairs.json     35 evaluation questions
└── tests/                 12 tests, no API key needed
```

---

## Design decisions

**Heading-aware chunking.** Splitting on markdown headings before windowing
stops a chunk from starting in "crop coefficients" and ending in "soil water".
Retrieval precision comes mostly from chunk boundaries, not from the model.

**A score threshold, not just top-k.** Top-k always returns k passages, even for
"what is the capital of France". Requiring a minimum similarity is what makes
refusal possible.

**Evaluation without an LLM.** Retrieval quality is where RAG systems actually
fail, and it can be measured deterministically. Generation quality needs a key,
so it sits behind a flag and never blocks CI.

**Fallbacks everywhere.** A demo that only runs with a paid key and a GPU is a
demo nobody clones.

**Reasons that add up.** The forecast model is a Ridge regression, so each
input's contribution in millimetres is exact. Contributions are summed into five
plain-language reasons; temperature, sun, humidity and wind are grouped with ET0
because ET0 is computed from them, and shown apart they partly cancel out. The
average forecast plus the reasons equals the forecast.

---

## Extending it

- Point `data/corpus/` at your own documents and rebuild — nothing else changes
- Add a reranker (cross-encoder) between retrieval and generation
- Add RAGAS faithfulness / answer-relevancy when an LLM key is available
- Swap the corpus loader for PDFs with `pypdf` if your sources are papers

## License

MIT — see [LICENSE](LICENSE).

## Author

**Vignesh Gunnala** — Data & AI Analyst, Limerick, Ireland
[Research site](https://vigneshgunnala.github.io/) · [LinkedIn](https://www.linkedin.com/in/vigneshgunnala/) · [GitHub](https://github.com/vigneshgunnala) · vigneshgunnala440@gmail.com
