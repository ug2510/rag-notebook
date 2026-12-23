# RAG Notebook: Retrieval, Generation, and Evaluation

A small retrieval-augmented generation (RAG) project built around a fictional store's policy documents. It finds the right policy paragraph for a customer question, has a small free language model write a cited answer from it, and then checks whether that answer can be trusted. The goal is to measure where each step works and where it fails, not to build a production chatbot.

## Status

| Part | Status |
|---|---|
| Retrieval (embeddings, vector search, Hit@K) | Done |
| Generation with numbered sources (4 prompt versions) | Done, results recorded |
| Citation check (deterministic) | Done, tested on made-up answers |
| Grounding check (word overlap) | Done, pilot on 10 answers |
| Combined check (citation + grounding + correct document) | Done, pilot on 10 answers |
| Abstention (unanswerable questions) | Not built |
| NLI or embedding-based grounding | Not built |
| Harder and new test questions | Not built |

## What it does

1. Splits five store policy documents into 10 paragraph chunks.
2. Converts each chunk into a 384-number vector with `all-MiniLM-L6-v2` (sentence-transformers).
2. Converts each chunk into a 384-number vector with `all-MiniLM-L6-v2` (sentence-transformers).
3. Converts each customer question into a vector the same way.
4. Returns the top 3 paragraphs by cosine similarity.
5. Passes those paragraphs to `Qwen/Qwen2.5-0.5B-Instruct` and asks for a short answer with numbered citations.
6. Checks each answer for citations, grounding, and whether it cites the expected document.

## Data

- **`docs/`:** five short made-up store documents (refund policy, shipping, warranty, store hours, loyalty program). Written for this project, so there are no copyright or privacy concerns.
- **`test_questions.csv`:** 10 customer questions, each with the document that should answer it. The wording is deliberately different from the documents, for example "money back" instead of "refund."
- **`generation_results_v3.csv`:** answers from prompt v3, with citation fields and hand grades.
- **`generation_results_v4.csv`:** answers from prompt v4, with citation fields, grounding fields, and hand grades.

## Method

**Retrieval.** Each paragraph and each question is embedded with the same model. Paragraphs are ranked by cosine similarity. Hit@K counts a question as correct if the expected document is in the top K.

**Generation.** Four prompts were tried on the same retrieved paragraphs:

- **v1:** strict instruction to reply "I don't know" unless the answer is in the sources.
- **v2:** asked for citations only when a source covers the topic.
- **v3:** asked for one or two complete sentences, with a citation example in the system prompt.
- **v4:** same as v3, plus a worked example in the user message showing a cited answer.

**Citation check (`check_citations`).** Deterministic. For each answer it checks:
- Has citation: at least one `[n]` marker is present.
- All valid: every marker points to a source that was actually given.
- Correct doc: one of the cited sources comes from the expected document.

It was tested on three made-up answers (a valid citation, an out-of-range citation, and no citation) and gave the expected result for each.

**Grounding check (`grounding_check`).** Each sentence that has a citation is compared with the cited paragraph. Stop words are removed, simple stemming is applied, and the share of the sentence's words that appear in the cited text is computed. The answer's score is the lowest sentence score, and it passes at 0.6 or higher.

**Combined check.** An answer passes only if it is non-empty, cites the expected document, and passes the grounding check.

## Results

### Retrieval

### Retrieval

| Metric | Score |
|---|---|
| Hit@3 | 10/10 |
| Hit@1 | 10/10 |

### Generation

| Prompt | What happened |
|---|---|
| v1 | Refused an answerable question ("I don't know"). |
| v2 | Returned only a citation marker, `[1]`, with no sentence. |
| v3 | Fluent answers, but 0 of 10 had a citation. Hand grades: 4 correct, 3 partly, 3 wrong. |
| v4 | 10 of 10 had a valid citation, but only 4 of 10 cited the expected document. Hand grades: 2 correct, 8 wrong. Five answers were only a marker such as `[3]`. |

The main finding: prompting for citations made the model cite more, but it grounded its answers less. Under v4 it cited the wrong document for most questions, and several answers were only a marker.

### Citation check

- v3: 0/10 with a citation.
- v4: 10/10 with a valid citation, 4/10 with the expected document.

A valid citation is not the same as a correct answer. The v4 answer for "How do I get my money back?" cites the warranty paragraph correctly, but the content is not relevant to refunds.

### Grounding and combined check (pilot, v4 answers)

| | Human: correct | Human: not correct |
|---|---|---|
| Combined check passes | 1 | 1 |
| Combined check fails | 1 | 7 |

The combined check agrees with the hand grades on 8 of 10 answers.

- **Correctly rejected:** 7 of 8 wrong answers, including the empty answers and the money-back answer that cited the wrong document.
- **False negative:** the reward-points answer, which is correct but was penalized because one generic sentence had low overlap with its source.
- **False positive:** the Saturday answer, "The stores are closed on Saturdays." It cites the store hours paragraph and reuses its words, but it contradicts the stated hours of 10:00 AM to 6:00 PM. Word overlap cannot detect contradictions.

### Limitations of these results

- **The rules were tuned on the same 10 rows.** The threshold and the minimum-sentence rule were chosen after seeing these labels, so the 8/10 agreement is optimistic. Treat this as a pilot, not a validated result.
- **One grader, and the first draft of the grades came from the assistant.** The labels were drafted by the assistant and accepted by the author. No second grader checked them, so agreement between graders is not measured.
- **The correct-doc check uses the expected document from the test file.** A deployed system would not know the right document in advance. Only the overlap and citation-validity parts would carry over to production.
- **Word overlap cannot detect contradictions or wrong-but-related claims.** The Saturday answer shows this. An NLI model is the likely fix, but it is not built yet.

## Setup

Requires Python 3.10 or newer. The first run downloads about 1 GB for the language model and about 90 MB for the embedding model.

Requires Python 3.10 or newer. The first run downloads about 1 GB for the language model and about 90 MB for the embedding model.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install sentence-transformers pandas jupyter ipykernel
jupyter lab
```

Open `rag.ipynb`, select the **RAG Notebook (.venv)** kernel, and run the cells from top to bottom. The retrieval cells must run before the generation and check cells. The generation results are also saved to CSV, so the evaluation can be rerun from the files if the kernel restarts.

## Files

- `rag.ipynb`: the full notebook (chunking, embeddings, search, Hit@K, generation prompts, citation check, grounding check)
- `docs/`: the five policy documents
- `test_questions.csv`: the 10 test questions with expected documents
- `generation_results_v3.csv`: prompt v3 answers, citation fields, and grades
- `generation_results_v4.csv`: prompt v4 answers, citation fields, grounding fields, and grades
- `.gitignore`: excludes the virtual environment and Jupyter checkpoints

## Next steps

1. **Abstention:** add 5 unanswerable questions (for example, "Do you sell pizza?") and check whether the system refuses them.
2. **Fresh evaluation:** write 10 to 15 new questions with hand grades, and test the combined rule on them. This checks whether the rule generalizes beyond the data it was tuned on.
3. **NLI grounding:** add an entailment model (for example, `cross-encoder/nli-deberta-v3-base`) to catch contradictions like the Saturday case, and compare it with word overlap against the same labels.

## License

Learning project. Add a license if you plan to share or reuse the code.