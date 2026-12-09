# Instructions for coding agents

This repository is the participant package of a one-day course on retrieval-augmented
generation and agents for power electronics manufacturing: seven notebooks, synthetic data and
the Python package `pe_rag`. Participants ran the notebooks in Google Colab during the course
and use the repository afterwards for their own use case. They have limited Python experience,
so clarity matters more than brevity.

## Layout

| Path | What it holds |
|---|---|
| `src/pe_rag/` | The package: `config` (settings from the environment, `.env` and `course.env`), `session` (start of a notebook session: key and endpoint check), `colab` (installer for a Colab runtime), `llm` (`get_chat_model`, the chat model of every call, and the usage count), `compat` (compatibility report for an endpoint), `ingestion`, `chunking`, `embeddings`, `vectorstore`, `retrieval` (BM25 retriever, hybrid search with `EnsembleRetriever`, filters, query rewriting), `reranking`, `generation`, `pipeline`, `evaluation`, `tools`, `agent`, `tracing`, `checks`, `walkthrough` (the `show_code` viewer of the notebooks) |
| `notebooks/` | Notebook W0 (the documents and the test set), five walkthrough notebooks and notebook 06 with an open task, executed with the models of the course and saved with their outputs (the reference run) |
| `data/corpus/`, `data/production.sqlite` | Synthetic documents (listed in `manifest.csv`) and production data |
| `data/eval/` | Test set and judge labels that every measurement of the course uses |
| `data/cache/` | Stored embeddings, agent traces and the results of your own evaluation run, git-ignored |
| `qa/eval_results.csv` | Evaluation results of the reference run |
| `docs/` | Setup guide, code tour, glossary, cheat sheet, tech stack |
| `tests/` | Unit tests. `mock_endpoint.py` is a local stand-in for an OpenAI-compatible API |
| `LICENSE`, `LICENSE-CC-BY-4.0.txt`, `CITATION.cff` | MIT licence for the code, CC BY 4.0 for the other material, and how to cite the author |

## Setup and commands

Run everything from the repository root.

```
uv sync                                   # install Python and all packages
uv run pytest                             # unit tests against the mock endpoint, no network needed
uv run ruff check                         # lint
uv run ruff format --check                # formatting
uv run jupyter lab                        # work with the notebooks
```

The notebooks call the model API of `course.env` or `.env` and need an API key: in `.env` as
`LLM_API_KEY`, or in Google Colab as the secret of the same name. In Colab the two setup cells of
each notebook clone the repository and call `pe_rag.colab.install_packages`.

## Conventions

- Python 3.12 or later, type hints and Google-style docstrings on every public function, ruff
  rules as configured in `pyproject.toml` (line length 100).
- Comments explain the why in plain words for readers with limited Python experience. Keep them
  when you change code, and write new ones in the same style.
- Paths with `pathlib`, settings only through `pe_rag.config.get_settings()`, every chat model
  from `pe_rag.llm.get_chat_model()` and the embeddings from `pe_rag.embeddings.get_embeddings()`,
  so that the settings, the embedding cache and the usage count keep working.
- The package is built on LangChain. Chat model, documents, text splitters, vector store,
  retrievers, chains, tools and the agent use its interfaces, and the parts that carry the ideas
  of the course (parsers, metadata filters, BM25, metrics, tools and the guard rails of the agent)
  are readable functions of the package behind them. Use only the maintained LangChain packages
  that `pyproject.toml` lists. `langchain-community` is archived, and installing it in Google
  Colab makes pip replace NumPy.
- British spelling and the terms of `docs/glossary.md`. No hype words, no exclamation marks, no
  emojis.

## Rules

- Never commit secrets. `.env` is git-ignored, and the API key belongs in `.env` or in the Colab
  secret `LLM_API_KEY`, never in a notebook, in `course.env` or in code.
- Do not modify `data/eval/`. The test set and the judge labels define what "better" means.
  Changing them to improve a score invalidates every comparison.
- Keep all data synthetic or public: no confidential company documents in this repository.
- Tests never call a real API. They run against `tests/mock_endpoint.py`, whose answers come from
  the rule-based stand-in in `tests/stub_model.py`, so they need neither network nor key.
- The PDF readers are held to the releases the course was measured with (`pyproject.toml`).
  A newer release can change the extracted text and with it every measured result.
- Do not weaken or delete a test to make it pass. Fix the code instead.
- Keep the licence files and `CITATION.cff`. Code copied into another project keeps the
  copyright notice of `LICENSE`, and other material that is shared or adapted credits its author
  as given in `CITATION.cff`.

## Helping a participant

When a participant asks for help, explain the existing code first:
`pe_rag.walkthrough.show_code(module, name)` prints any function with its line numbers, and
`docs/code_tour.md` gives the reading order. Change settings in `.env` before changing code,
and explain each change in a short comment.
