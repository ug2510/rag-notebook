# RAG Retrieval Notebook

A small retrieval system that finds the right store document for a customer question, using sentence embeddings and cosine similarity. It's the retrieval half of a RAG (Retrieval-Augmented Generation) pipeline. It doesn't generate answers yet.

## What it does

1. Splits five store policy documents into 10 paragraph chunks.
2. Converts each chunk into a 384-number vector with `all-MiniLM-L6-v2`.
3. Converts each customer question into a vector the same way.
4. Returns the most similar chunks using cosine similarity.
5. Checks whether the correct document appears in the top K results (Hit@K).

## Data

- `docs/`: five short made-up store documents (refunds, shipping, warranty, store hours, loyalty program), written for this project.
- `test_questions.csv`: 10 customer questions, each with the document that should answer it. The wording is deliberately different from the documents, such as "money back" versus "refund."

## Results

| Metric | Score |
|---|---|
| Hit@3 | 10/10 (1.00) |
| Hit@1 | 10/10 (1.00) |

Every correct document was ranked first. The test is small and the questions were written to match the documents, so these numbers are optimistic.

## Limitations

- Five documents and 10 questions are too small for reliable conclusions.
- Hit@K only checks whether the right document is found. It doesn't check whether a language model would write a correct answer.
- Chunks are split on blank lines, which works for short documents but not for long ones.
- The embedding model is a general-purpose English model, not tuned for customer support.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install sentence-transformers pandas jupyter ipykernel
jupyter lab
```

Open `rag.ipynb` and run the cells from top to bottom.