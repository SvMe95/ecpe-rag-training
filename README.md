# RAG and agents in power electronics manufacturing: the code of the afternoon

This repository is the participant package of the one-day ECPE training on
retrieval-augmented generation (RAG) and agents. The morning of the training explains how
language models, RAG and agents work. In the afternoon you run a small, complete engineering
assistant step by step in Google Colab. The code is finished: you predict what a cell will
show, run it and read the function behind the result. You do not have to write code.

All company data is fictional. Varnholt Power Modules, its products, lots, documents and
measurements were invented for this training. The values are realistic, but they are not for
engineering use.

> **Status on 1 December 2026.** Notebook 00 is complete. The walkthroughs W1 to W6 run from the
> first to the last cell; their texts are being revised for the live models of the course.

## Start here

You need a laptop with a browser and a Google account. Open notebook 00 in Google Colab and
follow it from top to bottom:

**[Open notebook 00 in Google Colab](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/00_setup_check.ipynb)**

Notebook 00 leads from an empty rented computer to the first answer of a language model in
five steps: a first cell, `git clone`, `pip install`, the API key and five short checks.

## The notebooks of the afternoon

| Time | Notebook | What you see | Open in Colab |
|---|---|---|---|
| 13:10 | 00 Setup | From an empty Colab runtime to the first answer of the model | [00_setup_check](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/00_setup_check.ipynb) |
| 13:35 | W1 Language model basics | A request and its reply, variation between answers, structured output, an answer without documents | [01_llm_basics](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/01_llm_basics.ipynb) |
| 14:00 | W2 A first RAG pipeline | Documents become chunks and vectors; the model answers from retrieved passages and cites them | [02_first_rag](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/02_first_rag.ipynb) |
| 14:35 | W3 Better retrieval | Tables read as tables, chunks along headings, metadata filters, hybrid search, reranking | [03_better_retrieval](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/03_better_retrieval.ipynb) |
| 15:25 | W4 Evaluation | A test set, search metrics, baseline against improved pipeline, a judge model and its validation | [04_evaluation](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/04_evaluation.ipynb) |
| 15:55 | W5 Agentic RAG | Tool calls, the agent loop and its trace, safeguards in code | [05_agentic_rag](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/05_agentic_rag.ipynb) |
| 16:30 | W6 Your own use case | The pipeline on a document of your choice, your own test questions, a new tool | [06_capstone](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/06_capstone.ipynb) |

Break: 15:10 to 15:25. Every notebook gets a Colab runtime of its own, so each one starts with
the same two setup cells, which repeat the setup of notebook 00 in a few lines. The folder
`notebooks/with_outputs/` holds every notebook once more, executed with all outputs, for
reading without running anything.

## The API key

The language model and the embedding model run at a provider and are reached through an API.
The instructor shows the key of the course in the room. Store it in Colab under *Secrets* with
the name `LLM_API_KEY` and switch on *Notebook access*; notebook 00 explains the three clicks.
The key is never typed into a cell and never stored in a notebook. It is switched off after the
course.

Without a key, every notebook still runs. The session then works offline: a small local model
embeds the texts, and a deterministic stand-in answers instead of the language model. Its text
answers start with `[OFFLINE STUB]`.

Colab and the model API are public cloud services. Use the fictional documents of this
repository or public documents only, and nothing confidential from your company.

## What is in the repository

| Path | Content |
|---|---|
| `notebooks/` | Notebook 00 and the six walkthroughs W1 to W6, without outputs |
| `notebooks/with_outputs/` | The same notebooks, executed offline and saved with their outputs |
| `src/pe_rag/` | The Python package: one readable module per step of the pipeline |
| `data/corpus/` | 46 fictional documents (PDF, Word, Markdown) and their manifest |
| `data/eval/` | 46 test questions with reference answers, and expert grades for the judge |
| `data/production.sqlite` | Fictional production data for the tools of the agent |
| `qa/eval_results.csv` | The evaluation results of the reference run that the slides quote |
| `docs/` | Setup guide, a tour of the code, glossary, cheat sheet and notes on the tools used |
| `tests/` | Unit tests, among them a mock endpoint that stands in for the API |
| `course.env` | The settings of the course: endpoint and model names, no key |

`docs/code_tour.md` lists, for every step of every walkthrough, the function to read. The
pipeline is plain Python without a framework, so that every step is visible.

## After the course

- **In Colab with your own key.** Store your own API key as the secret `LLM_API_KEY`. The models
  of the course are named in `course.env`.
- **On your own computer.** Install [uv](https://docs.astral.sh/uv/), then run `uv sync` and
  `uv run python -m pe_rag.download_models` in the repository folder and start
  `uv run jupyter lab`. Copy `.env.example` to `.env` for your key or your own endpoint.
  `docs/participant_setup.md` has the details.
- **Another model or provider.** Any OpenAI-compatible Chat Completions endpoint works: another
  cloud provider, a company gateway or an inference server in your own data centre such as vLLM
  or the llama.cpp server. Only the settings in `.env` change, no code.
- **Fully offline.** Set `TRAINING_OFFLINE=1` in `.env`.

The section "Going further" at the end of each notebook names next steps for your own use
case, and walkthrough W6 runs the pipeline on your own documents.
