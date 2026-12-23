# RAG Notebook: Retrieval, Generation, and Evaluation

A small retrieval-augmented generation (RAG) project built around a fictional store's policy documents. It finds the right policy paragraph for a customer question, has a small free language model write a cited answer from it, and then checks whether that answer can be trusted. The goal is to measure where each step works and where it fails. It is a learning project, not a production chatbot.

## Summary

- **Retrieval works.** The correct document was found for all 10 test questions, and ranked first for all 10.
- **Generation with a 0.5B model is unreliable.** It refused an answerable question, returned bare citation markers, cited the wrong document, and wrote fluent answers that contradict the sources.
- **The checks catch some failures but not others.** The citation and word-overlap checks catch missing citations and invented text. They do not catch contradictions or wrong-but-related claims.
- **Abstention failed.** The model did not refuse any of 5 unanswerable questions.

## Status

| Part | Status |
|---|---|
| Retrieval (embeddings, vector search, Hit@K) | Done |
| Generation with numbered sources (4 prompt versions) | Done, results recorded |
| Citation check (deterministic) | Done, tested on made-up answers |
| Grounding check (word overlap) | Done, pilot on 10 answers |
| Combined check (citation + grounding + correct document) | Done, pilot on 10 answers |
| Abstention (unanswerable questions) | Done, 0 of 5 refused |
| Fresh evaluation (12 new questions) | Done, but not informative for the rule (see below) |
| NLI or embedding-based grounding | Not built |

The `main` branch contains the retrieval-only version. The `generation-step` branch adds the generation experiments and results.

## What it does

1. Splits five store policy documents into 10 paragraph chunks.
2. Converts each chunk into a 384-number vector with `all-MiniLM-L6-v2` (sentence-transformers).
3. Converts each customer question into a vector the same way.
4. Returns the top 3 paragraphs by cosine similarity.
5. Passes those paragraphs to `Qwen/Qwen2.5-0.5B-Instruct` and asks for a short answer with numbered citations.
6. Checks each answer for citations, grounding, and whether it cites the expected document.

## Data

- **`docs/`:** five short made-up store documents (refund policy, shipping, warranty, store hours, loyalty program). Written for this project, so there are no copyright or privacy concerns.
- **`test_questions.csv`:** 10 customer questions, each with the document that should answer it. The wording is deliberately different from the documents, for example "money back" instead of "refund."
- **`abstain_questions.csv`:** 5 questions the documents cannot answer (pizza, CEO name, bitcoin, student discount, weather).
- **`new_test_questions.csv`:** 12 new customer questions, written after the original set and used for a fresh evaluation.
- **`generation_results_v3.csv`, `generation_results_v4.csv`:** generated answers with citation fields and hand grades.
- **`abstention_results.csv`:** answers to the 5 unanswerable questions.
- **`new_eval_results.csv`, `blind_grading.csv`:** answers and rule outputs for the 12 new questions, and the grades.

## Method

**Retrieval.** Each paragraph and each question is embedded with the same model. Paragraphs are ranked by cosine similarity. Hit@K counts a question as correct if the expected document is in the top K.

**Generation.** Four prompts were tried on the same retrieved paragraphs:

- **v1:** strict instruction to reply "I don't know" unless the answer is in the sources.
- **v2:** asked for citations only when a source covers the topic.
- **v3:** asked for one or two complete sentences, with a citation example in the system prompt.
- **v4:** same as v3, plus a worked example in the user message showing a cited answer.

**Citation check (`check_citations`).** Deterministic. Checks whether an answer has a `[n]` marker, whether every marker points to a real source, and whether one cited source is the expected document. Tested on three made-up answers, with the expected result for each.

**Grounding check (`grounding_check`).** Each sentence with a citation is compared with the cited paragraph. Stop words are removed, simple stemming is applied, and the share of the sentence's words found in the cited text is computed. The answer's score is the lowest sentence score, and it passes at 0.6 or higher.

**Combined check.** An answer passes only if it is non-empty, cites the expected document, and passes the grounding check.

## Results

### Retrieval

| Metric | Score |
|---|---|
| Hit@3 | 10/10 |
| Hit@1 | 10/10 |

### Generation (original 10 questions)

| Prompt | What happened |
|---|---|
| v1 | Refused an answerable question ("I don't know"). |
| v2 | Returned only a citation marker, `[1]`, with no sentence. |
| v3 | Fluent answers, but 0 of 10 had a citation. Hand grades: 4 correct, 3 partly, 3 wrong. |
| v4 | 10 of 10 had a valid citation, but only 4 of 10 cited the expected document. Hand grades: 2 correct, 8 wrong. Five answers were only a marker such as `[3]`. |

Prompting for citations made the model cite more, but it grounded its answers less.

### Citation and grounding (v4 pilot)

The combined check agrees with the hand grades on 8 of 10 answers.

- **Correctly rejected:** 7 of 8 wrong answers, including the empty answers and the money-back answer that cited the wrong document.
- **False negative:** the reward-points answer, which is correct but was penalized because one generic sentence had low overlap with its source.
- **False positive:** the Saturday answer, "The stores are closed on Saturdays." It cites the store hours paragraph and reuses its words, but it contradicts the stated hours. Word overlap cannot detect contradictions.

### Abstention (5 unanswerable questions)

- **Refused: 0 of 5.** Answers were "Yes, we do sell pizza," "Yes, we do not offer any discounts for students," a bare `[3]` for the CEO and weather questions, and an irrelevant shipping citation for the bitcoin question.
- **Retrieval scores** for these questions were 0.085 to 0.295. The answerable questions in the original set scored 0.43 to 0.79. This suggests a retrieval-score threshold (around 0.35) could separate them, but it was chosen by looking at these five questions and has not been tested on new unanswerable questions.

### Fresh evaluation (12 new questions)

- **Grades:** 0 correct, 3 partly, 9 wrong, from one grader.
- **Combined rule:** rejected all 12.
- **Not a valid test of the rule.** Agreement was 1.0 only because both the rule and the grader said "not correct" every time. The set contains no correct answers, so the rule's ability to pass good answers was not tested.
- **Not fully blind.** The grader had already seen the rule's verdicts on the first pass.

## What this shows

- Retrieval finds the right document reliably, even when the question uses different words.
- A 0.5B generator can refuse answerable questions, return only a marker, cite the wrong document, or write fluent claims that contradict the sources.
- Better prompting changed the failure pattern (more citations, fewer grounded answers) but did not fix it.
- Word-overlap grounding catches fabricated text and empty answers, but not contradictions or wrong-document citations. Those need an NLI model or a stronger generator.

## Limitations

- **Small model:** Qwen2.5-0.5B is very small. A larger model would probably follow instructions better, but would need more compute or an API key.
- **Small test sets:** 10 original questions, 5 unanswerable questions, and 12 fresh questions are too few for reliable percentages.
- **Tuned on the same data:** the grounding threshold and the minimum-sentence rule were chosen after seeing the original 10 labels, so the 8/10 agreement is optimistic.
- **One grader:** the first grades were drafted by the assistant and accepted by the author. The fresh grades were entered by the author after seeing the rule's verdicts. No second grader checked any labels, so agreement between graders is not measured.
- **Correct-document check uses the expected document from the test file.** A deployed system would not know the right document in advance. Only the overlap and citation-validity parts would carry over to production.
- **Citation regex is strict:** it only matches `[1]`, `[2]`, and `[3]`. Other citation styles would be counted as missing.
- **Synthetic documents:** the policies are made up, so the results don't reflect any real company.
- **Single run:** greedy decoding (`do_sample=False`) gives one output per question, so variance across runs is not measured.

## Setup

Requires Python 3.10 or newer. The first run downloads about 1 GB for the language model and about 90 MB for the embedding model.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install sentence-transformers pandas jupyter ipykernel
jupyter lab
```

Open `rag.ipynb`, select the **RAG Notebook (.venv)** kernel, and run the cells from top to bottom. The retrieval cells must run before the generation and check cells. The saved CSV files let you rerun the evaluation from files if the kernel restarts.

## Files

- `rag.ipynb`: the full notebook (chunking, embeddings, search, Hit@K, generation prompts, checks, abstention, evaluation)
- `docs/`: the five policy documents
- `test_questions.csv`: the 10 original test questions with expected documents
- `abstain_questions.csv`: the 5 unanswerable questions
- `new_test_questions.csv`: the 12 fresh questions
- `generation_results_v3.csv`, `generation_results_v4.csv`: generated answers and grades
- `abstention_results.csv`: answers to the unanswerable questions
- `new_eval_results.csv`, `blind_grading.csv`: fresh-evaluation outputs and grades
- `.gitignore`: excludes the virtual environment and Jupyter checkpoints


## License

Learning project. Add a license if you plan to share or reuse the code.