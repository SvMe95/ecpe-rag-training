# Instructions for coding agents

This repository is the participant package of a one-day course on retrieval-augmented
generation and agents for power electronics manufacturing: seven notebooks, synthetic data and
the Python package `pe_rag`. Participants ran the notebooks in Google Colab during the course
and use the repository afterwards for their own use case. They have limited Python experience,
so clarity matters more than brevity.

## Layout

| Path | What it holds |
|---|---|
| `src/pe_rag/` | The package: `config` (settings from the environment, `.env` and `course.env`), `session` (start of a notebook session: key, live or offline), `colab` (installer for a Colab runtime), `llm` (the only LLM client), `compat` (compatibility report for an endpoint), `offline_stub`, `ingestion`, `chunking`, `embeddings`, `vectorstore`, `retrieval` (BM25, fusion, filters), `reranking`, `generation`, `pipeline`, `evaluation`, `tools`, `agent`, `tracing`, `checks`, `walkthrough` (the `show_code` viewer of the notebooks), `download_models` |
| `notebooks/` | Notebook 00 (setup) and six walkthrough notebooks, without outputs |
| `notebooks/with_outputs/` | The same notebooks executed offline with their outputs |
| `data/corpus/`, `data/production.sqlite` | Synthetic documents (listed in `manifest.csv`) and production data |
| `data/eval/` | Test set and judge labels: the measuring instrument of the course |
| `data/cache/` | Downloaded models, built indexes, traces and recorded answers; git-ignored |
| `qa/eval_results.csv` | Evaluation results of the reference run |
| `docs/` | Setup guide, code tour, glossary, cheat sheet, tech stack |
| `tests/` | Unit tests; `mock_endpoint.py` is a local stand-in for an OpenAI-compatible API |
| `LICENSE`, `LICENSE-CC-BY-4.0.txt`, `CITATION.cff` | MIT licence for the code, CC BY 4.0 for the other material, and how to cite the author |

## Setup and commands

Run everything from the repository root.

```
uv sync                                   # install Python and all packages
uv run python -m pe_rag.download_models   # local embedding model for the offline mode
uv run pytest                             # unit tests, no network needed
uv run ruff check                         # lint
uv run ruff format --check                # formatting
uv run jupyter lab                        # work with the notebooks
```

Set `TRAINING_OFFLINE=1` to run without network access or API key. In Google Colab the two
setup cells of each notebook clone the repository and call `pe_rag.colab.install_packages`.

## Conventions

- Python 3.12 or later, type hints and Google-style docstrings on every public function, ruff
  rules as configured in `pyproject.toml` (line length 100).
- Comments explain the why in plain words for readers with limited Python experience. Keep them
  when you change code, and write new ones in the same style.
- Paths with `pathlib`; settings only through `pe_rag.config.get_settings()`; every model call
  through `pe_rag.llm.LLMClient`, so that the offline mode, the request adaptations and the
  usage count keep working.
- The RAG pipeline stays plain Python. Do not add a framework to `src/pe_rag/`.
- British spelling and the terms of `docs/glossary.md`. No hype words, no exclamation marks, no
  emojis.

## Rules

- Never commit secrets. `.env` is git-ignored; the API key belongs in `.env` or in the Colab
  secret `LLM_API_KEY`, never in a notebook, in `course.env` or in code.
- Do not modify `data/eval/`. The test set and the judge labels define what "better" means;
  changing them to improve a score invalidates every comparison.
- Keep all data synthetic or public: no confidential company documents in this repository.
- Keep the offline stub clearly labelled: every stub text answer starts with `[OFFLINE STUB]`,
  and every stub reply reports its source as `stub`.
- The PDF readers are held to the releases the course was measured with (`pyproject.toml`).
  A newer release can change the extracted text and with it every measured result.
- Do not weaken or delete a test to make it pass. Fix the code instead.
- Keep the licence files and `CITATION.cff`. Code copied into another project keeps the
  copyright notice of `LICENSE`, and other material that is shared or adapted names its author
  as the README describes under "Licence and citation".

## Helping a participant

When a participant asks for help, explain the existing code first:
`pe_rag.walkthrough.show_code(module, name)` prints any function with its line numbers, and
`docs/code_tour.md` gives the reading order. Change settings in `.env` before changing code,
explain each change in a short comment, and point to the checkpoint cell that tests a result
instead of editing the checkpoint.
