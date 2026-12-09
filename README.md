# Personal RAG LLM

An educational, hands-on project for learning how to build a personal
Retrieval-Augmented Generation (RAG) system from a Machine Learning Engineering
perspective. The examples are introduced step by step, with explanations aimed
at readers who are still learning Python and machine learning.

## What is RAG?

A language model can write fluent answers, but it does not automatically know
what is in your files. RAG adds a search step: it finds relevant passages in a
collection of documents and provides those passages to a language model as
context for an answer.

In simple terms, a RAG system:

1. Reads documents and splits them into smaller passages.
2. Searches those passages for ones related to a question.
3. Gives the selected passages to a language model.
4. Produces an answer grounded in the supplied information.

This project is building those parts one at a time. It currently covers
document loading, chunking, retrieval, preparing retrieved passages as answer
context, and locally generated answers. The end-to-end demo now passes
retrieved, reranked passages into answer generation.

## Project setup

The project has been developed with Python 3.12 and a virtual environment. From
the repository directory, activate the environment:

```bash
source .venv/bin/activate
```

Install the project's Python packages:

```bash
python -m pip install -r requirements.txt
```

Run commands below from the repository root. Tests need `PYTHONPATH=src` so
Python can find the project's modules:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The first dense-retrieval run downloads the embedding model. The first hybrid
retrieval run also downloads a reranker model. Later runs normally use the
locally cached models.

### Local answer-generation model

The project will use [Ollama](https://ollama.com/download/mac) to run a
downloaded language model locally. Ollama's macOS guide requires Sonoma 14 or
newer; the reported macOS 27.0.1 is newer than that minimum.

The first model for this learning project is `qwen3:4b`. Ollama lists it as a
4-billion-parameter model in a quantized format, with a download size of about
2.5 GB. Model files are stored in Ollama's local model directory, not in this
repository. Inference with the downloaded local model does not require sending
document text to a hosted model.

The local smoke test succeeded with Ollama 0.40.19 and `qwen3:4b`. This
confirms local generation works. A follow-up test also supplied synthetic
passages with chunk IDs; the model answered using those passages and cited
their IDs. This is a useful demonstration, not a guarantee that every answer
will be grounded correctly.

## Current learning stages

### 1. Load and chunk documents

The scripts in `src/` load text files, then split them into chunks. The current
chunker keeps sentences together up to a character limit and can repeat a
sentence between neighboring chunks.

Chunk size affects search: a very large chunk may contain unrelated material,
while a very small chunk may not include enough context to answer a question.
Character count is a simple teaching limit, not the same thing as a model's
token limit.

### 2. Keep track of sources

`src/ingest_corpus.py` turns each chunk into a record containing its text, a
chunk ID, and the filename it came from. Source information lets the system
trace a search result back to its document.

The synthetic documents in `data/demo/` are safe examples for experiments.
Personal source documents belong in `data/raw/`, which is ignored by Git.

### 3. Compare retrieval methods

Retrieval means searching the chunk collection for passages that may help
answer a question. The project compares:

- **BM25:** a keyword search method. It works well when query words overlap
  with the document, but can miss a paraphrase that uses different words.
- **Dense retrieval:** an embedding model turns each passage and question into
  a numerical vector. The system ranks passages by vector similarity, which
  can help match related meanings even when wording differs.
- **Hybrid retrieval (RRF):** Reciprocal Rank Fusion combines the BM25 and
  dense rankings. It combines ranks rather than raw scores because BM25 and
  vector similarity use different score scales.
- **Reranking:** a cross-encoder examines a question and each candidate passage
  together, then reorders those candidates by relevance. This is a more
  involved scoring step, so it is applied after an initial search.

The current reranker,
[`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2),
was trained for the MS MARCO passage-ranking task. Its output is a ranking
score, not a probability that a passage is correct.

Run the retrieval comparison with:

```bash
python src/retrieve_hybrid.py
```

The embedding model runs locally; on the development Apple silicon machine it
uses the MPS device. Model downloads come from Hugging Face, but the code uses
the downloaded model locally for inference.

### Candidate generation: an important limit

The first search stage is called **candidate generation**. Its job is to find a
shortlist of passages that might be useful. In `src/retrieve_hybrid.py`, the
BM25 and dense retrievers each produce a ranking, and the reranker receives the
unique passages found in their top three results.

The reranker can improve the order of passages in that shortlist, but it
**cannot find a relevant passage that candidate generation left out**. For
example, if both first-stage retrievers put the correct passage below their
top-three cutoff, the reranker never sees it and cannot move it to the top.
This is why retrieval quality must be checked before interpreting reranker
results. Larger systems often retrieve a larger shortlist first, then rerank
it; the shortlist size trades off recall, speed, and compute.

In this educational script, the demo corpus has only six chunks, so the
first-stage rankings cover the full corpus before the reranker's top-three
shortlists are combined. This keeps the example small and easy to inspect. A
real system would usually avoid ranking every passage for every question.

### 4. Prepare evidence context

`src/context_builder.py` formats the highest-ranked chunks as evidence for a
future answer-generation step. Each passage includes its chunk ID and source
filename, giving a generated answer a citation label that can be traced back
to the original text.

The context builder limits the number of passages and removes repeated chunk
IDs. It does not yet detect different chunks that contain overlapping or
near-duplicate text. Because the chunker intentionally overlaps neighboring
chunks, a context preview can repeat a sentence. Repeated evidence uses space
that could otherwise hold additional information; a later improvement could
select passages for both relevance and diversity.

### 5. Generate an answer from retrieved evidence

`src/ollama_generation.py` sends a question and labeled evidence passages to
the local Ollama chat API. Its instructions ask the model to answer only from
the supplied evidence, cite chunk IDs, and say when the evidence is
insufficient. The HTTP request goes to `localhost`, not a hosted model API.

`src/retrieve_hybrid.py` now connects retrieval to generation: it finds and
reranks chunks, formats the top passages with source labels, then passes that
context and the question to the local model. In a smoke test, the generated
answer cited `[embeddings-001]` and `[embeddings-002]`; both IDs were present
in the evidence preview and supported the answer. When asked for the exact
weight of the embedding model with those same passages, it said it did not
know based on the provided sources.

Prompt instructions encourage citations and grounded answers, but the model
can still make mistakes. Check that each cited chunk was actually provided,
that it supports the claim, and that unsupported questions are handled
appropriately. `src/citation_checks.py` provides a small automated check that cited chunk IDs
appear in the supplied context. The integrated run reports `True` for each
answer in the current demo. Its unit tests also cover unknown and missing
citation labels. This check does not establish that the passage supports the
claim; that still needs a semantic review. Retrieval Recall@k does not measure
answer correctness or citation faithfulness.

## Evaluation

`data/evaluation/retrieval_queries.json` contains sample questions paired with
the filenames expected to be relevant. The scripts report **Recall@k**: the
fraction of expected relevant sources found among the first `k` results.

The current four-query synthetic evaluation produced:

| Method | Average Recall@1 | Average Recall@3 |
| --- | ---: | ---: |
| BM25 | 0.75 | 0.75 |
| Dense | 1.00 | 1.00 |
| Hybrid (RRF) | 0.75 | 1.00 |
| Reranked | 1.00 | 1.00 |

These are learning results, not a reliable benchmark: four questions and three
short documents are too few to establish which method is generally best.
Recall is also measured at the **source-file** level, so it does not prove that
the exact retrieved chunk contains a complete answer. A stronger evaluation
will need more varied questions and labels at the passage level.

## Learning approach

This is designed to be interactive: work through one concept at a time, type
and run the code yourself, and use the results to guide the next step. The
README will grow with plain-language explanations as new project components
are added.
