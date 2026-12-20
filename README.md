# RAG Notebook: Retrieval, Generation, and Failure Analysis

A small retrieval-augmented generation (RAG) project built around a fictional store's policy documents. It finds the right policy paragraph for a customer question, then tries to write an answer from that paragraph using a small free language model. The main goal is to measure where each step works and where it fails.

## Status

| Part | Status |
|---|---|
| Retrieval (embeddings, vector search, Hit@K) | Done |
| Generation with numbered sources (3 prompt versions) | Done, results recorded |
| Citation check | Not built yet |
| Grounding check | Not built yet |
| Abstention (unanswerable questions) | Not built yet |
| Harder test questions | Not built yet |

The `main` branch contains the retrieval-only version. The `generation-step` branch adds the generation experiments and results.

## What it does

1. Splits five store policy documents into 10 paragraph chunks.
2. Converts each chunk into a 384-number vector with `all-MiniLM-L6-v2` (sentence-transformers).
3. Converts each customer question into a vector the same way.
4. Returns the top 3 most similar paragraphs using cosine similarity.
5. Passes those paragraphs to `Qwen2.5-0.5B-Instruct` and asks for a cited answer.

## Data

- **`docs/`:** five short made-up store documents: refund policy, shipping, warranty, store hours, and loyalty program. Written for this project, so there are no copyright or privacy concerns.
- **`test_questions.csv`:** 10 customer questions, each with the document that should answer it. The wording is deliberately different from the documents (for example, "money back" versus "refund").
- **`generation_results_v3.csv`:** the 10 generated answers from prompt v3, with the cited source numbers and a hand-written `human_grade` column (correct, partly, wrong).

## Results

### Retrieval

| Metric | Score |
|---|---|
| Hit@3 | 10/10 (1.00) |
| Hit@1 | 10/10 (1.00) |

Every correct document was ranked first. The test set is small and the questions were written to match the documents, so these numbers are likely optimistic.

### Generation

Three prompt versions were tried on the same retrieval results:

| Prompt | What happened |
|---|---|
| v1: strict "reply exactly: I don't know" | Refused an answerable question ("I don't know") even though the refund paragraph covers it. |
| v2: "only say you don't know if no source mentions the topic" | Returned only a citation marker: `[1]`, with no sentence. |
| v3: one or two complete sentences, with a citation example | Fluent answers, but 0 of 10 contained a citation in `[n]` format. |

Hand-grading of the v3 answers, against the source paragraphs:

| Grade | Count | Example |
|---|---|---|
| Correct | 4 | "1 point for every dollar spent" |
| Partly correct | 3 | Right direction, but missing a key condition (for example, the two-year electronics warranty) |
| Wrong | 3 | Invented a refund process, gave the order-processing time instead of delivery time, said the store is open on Christmas |

The wrong answers are the important finding. The model stated its answers confidently, and the Christmas answer contradicts the store hours paragraph. The refund answer invents steps that appear in no source.

## What this shows

- **Retrieval works.** The right document is found reliably, even when the question uses different words.
- **Generation is unreliable with a 0.5B model.** It can refuse answerable questions, return only a marker, or write fluent answers that aren't supported by the sources.
- **Prompt wording matters a lot,** but a better prompt didn't fix the grounding problem. That's why the citation and grounding checks are the next step.

## Limitations

- **Small model:** Qwen2.5-0.5B is very small. A larger model would probably follow citation instructions better, but would need more compute or an API key.
- **Small test set:** 10 questions is too few for reliable percentages.
- **One grader:** The grades were written by one person, with no second check and no agreement measurement.
- **Citation regex is strict:** It only matches `[1]`, `[2]`, and `[3]`. Other citation styles would be counted as missing.
- **Synthetic documents:** The policies are made up, so the results don't reflect any real company.
- **Single run:** Greedy decoding (`do_sample=False`) gives one deterministic output per question, so variance across runs is not measured.

## Setup

Requires Python 3.10 or newer. The first run downloads about 1 GB for the language model and about 90 MB for the embedding model.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install sentence-transformers pandas jupyter ipykernel
jupyter lab
```

Open `rag.ipynb` and run the cells from top to bottom in the **RAG Notebook (.venv)** kernel. The retrieval cells must run before the generation cells.

## Next steps

1. Citation check: a deterministic check that every `[n]` points to a real source and to the expected document.
2. Grounding check: compare each answer sentence with its cited source, using word overlap first, then embedding similarity or an NLI model, and calibrate against the hand grades.
3. Abstention: add 5 unanswerable questions and check whether the system refuses them.

## Files

- `rag.ipynb`: the full notebook (chunking, embeddings, search, Hit@K, generation)
- `docs/`: the five policy documents
- `test_questions.csv`: the 10 test questions with expected documents
- `generation_results_v3.csv`: generated answers and hand grades
- `.gitignore`: excludes the virtual environment and Jupyter checkpoints

## License

Learning project. Add a license if you plan to share or reuse the code.
