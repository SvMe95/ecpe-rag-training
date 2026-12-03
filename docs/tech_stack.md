# Tech stack

The afternoon runs in Google Colab against two models at OpenAI. After the course the same code
runs on your own computer, against another provider or fully offline. This page lists what is
used in each case and why.

How the versions were checked:

- **Google Colab.** Read on 2026-12-01 from the package list that Colab publishes for its runtime
  (repository `googlecolab/backend-info`, file `pip-freeze.txt`), and checked in a rehearsal
  run on the same day. The two differed in `numpy`: the list names 2.1.3, the rehearsal runtime
  brought 1.26.4. Colab updates the runtime without notice; step S3 of notebook 00 prints the
  versions a session really uses.
- **Your own computer.** Verified on 2026-11-25 against PyPI; release dates are the upload dates
  of the release files. `uv.lock` pins every version, and `requirements.txt` holds the same
  versions for installations with pip.
- **Models.** Names, limits and list prices were read on 2026-11-30 from the provider's
  [model page](https://developers.openai.com/api/docs/models/gpt-6-luna),
  [embedding guide](https://developers.openai.com/api/docs/guides/embeddings) and
  [price list](https://developers.openai.com/api/docs/pricing). Check the prices again before
  you plan a budget.

## In the course: Google Colab

| Component | Version | Role in the course |
|---|---|---|
| Google Colab, free CPU runtime | Linux with Python 3.13.18 | The rented computer that runs the notebooks; nothing is installed on the laptop |
| `openai` | 2.54.0, preinstalled | Client for the Chat Completions and the embeddings interface |
| `numpy` | 2.4.6, preinstalled (Colab's package list names 1.26.4) | Vectors and the in-process vector store |
| `pandas` | 2.2.3, preinstalled | Tables in the walkthroughs |
| `matplotlib` | 3.10.0, preinstalled | Comparison chart in walkthrough W4 |
| `python-dotenv` | 1.2.4, preinstalled | Reads the settings files `course.env` and `.env` |
| `pypdf` | 7.1.1, added in step S3 | Naive PDF text extraction, the parsing baseline |
| `pdfplumber` | 0.11.9, added in step S3 | Table-aware PDF parsing |
| `pdfminer.six`, `pypdfium2` | 20251230 and 5.15.2, added in step S3 | Used by pdfplumber |
| `python-docx` | 1.2.0, added in step S3 | DOCX parsing |

The installation adds six packages, the five above and the course package `pe_rag`, and replaces
none. `pe_rag.colab.install_packages` writes the list of installed packages into a constraint file
and passes it to pip, so every package of the runtime keeps its version. Without the constraint,
pip would choose pdfplumber 0.11.11, which needs a newer Pillow than Colab ships, and replacing a
package in use would force a restart of the runtime. Both pdfplumber releases extract the same
text from the 33 PDF files of the corpus.

Colab lists NumPy twice. Python loads NumPy 2.4.6, while a leftover entry without a file list
still names 1.26.4, and pip reads that first entry, as does the version list of step S3. The
constraint file therefore names the first entry of each package. With the version that Python
loads, pip tried to remove the leftover entry, failed and installed without the constraint, which
replaced Pillow (rehearsal of 3 December 2026).

`pyproject.toml` holds `pypdf` below 7.2: that release joins the cells of a table row in one line,
which changes what the naive parser of walkthrough W3 shows and the baseline numbers of W4. It
accepts `numpy` from 1.26 on: the code uses no feature of NumPy 2, and all seven notebooks give
the numbers of the reference run with NumPy 1.26.4, pandas 2.2.3, matplotlib 3.10.0 and
openai 2.54.0. A higher lower bound would make pip try to replace the NumPy 1.26.4 that it sees
in the runtime while the session has NumPy loaded.

In the offline mode, plan B of the course, Colab also installs `onnxruntime` and downloads the
local embedding model (about 90 MB). `tokenizers` is preinstalled.

## Models

| Model | Where it runs | Role | Notes |
|---|---|---|---|
| `gpt-6-luna` | OpenAI API | Generation, LLM-as-a-judge and the agent | The low-priced, fast model of the GPT-6 family. It can reason before it answers; the course sets the reasoning effort to `none`, so answers arrive fast and tool calls work through Chat Completions. Standard price, read on 30 November and again on 2 December 2026: 0.10 USD per million input tokens and 0.50 USD per million output tokens; Batch and Flex processing cost half and answer more slowly. |
| `text-embedding-3-small` | OpenAI API | Embedding model, 1,536 dimensions | List price about 0.02 USD per million tokens. One indexing run of the corpus embeds about 22,000 tokens. |
| all-MiniLM-L6-v2 (sentence-transformers), ONNX export packed by the Chroma project | Locally, files in `data/cache/models/` | Embedding model of the offline mode, 384 dimensions, about 90 MB | Small and fast on a laptop CPU, English only. The executed notebooks in `notebooks/with_outputs/` and `qa/eval_results.csv` were measured with it. |
| ms-marco-MiniLM-L6-v2 (cross-encoder), optional | Locally | Reranker | Downloaded from Hugging Face only with `uv run python -m pe_rag.download_models --with-reranker`. Without it, the lexical fallback reranker runs and names itself in every output. |

The names of the two API models and their prices are settings in `course.env`, not code. Larger
embedding models score higher on public benchmarks such as
[MTEB](https://arxiv.org/abs/2210.07316), and a
[comparison of leaderboard models](https://modal.com/blog/mteb-leaderboard-article) advises a
benchmark on your own data: the test set of walkthrough W4 decides whether a change pays off. For
confidential data, serve an open-weight model on-premises with [vLLM](https://docs.vllm.ai/) or
the [llama.cpp server](https://github.com/ggml-org/llama.cpp) and set the four settings that
select the model service: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` and `EMBEDDING_MODEL`. The
embeddings then go to the same server unless `EMBEDDING_BASE_URL` names another, so the chunks
no longer leave the company network during indexing.

A complete run of all seven notebooks sends about 75 chat requests and embeds about 210,000
tokens. At the list prices above that is one to two US cents per participant. The
last code cell of every notebook prints the requests, the tokens and the estimated cost of the
session.

## On your own computer

| Component | Version | Released | Role |
|---|---|---|---|
| Python | 3.14.10 | 2026-10-25 (release page on python.org, checked on 2026-11-29) | Runs all code and notebooks. Python 3.12 or later works; `uv` installs 3.14. |
| uv | 0.13.10 | 2026-11-24 | Installs Python and the locked packages on Windows, macOS and Linux, without administrator rights |
| `openai` | 3.59.0 | 2026-11-24 | Client for any OpenAI-compatible Chat Completions and embeddings endpoint |
| `python-dotenv` | 1.2.4 | 2026-10-01 | Reads the settings from `.env` and `course.env` |
| `numpy` | 2.5.5 | 2026-11-15 | Vectors and the in-process vector store |
| `pandas` | 3.1.1 | 2026-11-04 | Tables in the walkthroughs |
| `matplotlib` | 3.11.2 | 2026-09-11 | Comparison chart in walkthrough W4 |
| `pypdf` | 7.1.1 | 2026-11-18 | Naive PDF text extraction, the parsing baseline |
| `pdfplumber` | 0.11.11 | 2026-11-21 | Table-aware PDF parsing |
| `python-docx` | 1.2.0 | 2025-06-16 | DOCX parsing (newest release) |
| `onnxruntime` | 1.32.0 | 2026-11-13 | Runs the local embedding model and the optional reranker on the CPU, without PyTorch |
| `tokenizers` | 0.23.3 | 2026-10-09 | Tokeniser of the local models |
| `jupyterlab` | 4.6.6 | 2026-11-06 | Notebook environment |
| `ipykernel` | 7.4.0 | 2026-09-29 | Python kernel for the notebooks |

The client code runs with both major versions of the `openai` package in these tables: the unit
tests pass with 2.54.0 and with 3.59.0.

## Build and quality tools (development group)

`pyproject.toml` sets `default-groups = ["dev", "local", "notebook"]`, so `uv sync` also installs
these tools. `ruff` and `pytest` check any change you make to the code; the other tools build the
course material. For a smaller installation run `uv sync --no-dev`; the notebooks need none of
these tools.

| Package | Version | Released | Role |
|---|---|---|---|
| `ruff` | 0.17.6 | 2026-11-19 | Lint and format for code and notebooks |
| `pytest` | 9.2.0 | 2026-10-27 | Unit tests |
| `nbclient` | 0.11.0 | 2026-06-05 | Executes the notebooks in the build and in the checks |
| `nbformat` | 5.11.1 | 2026-08-17 | Writes the notebooks |
| `python-pptx` | 1.0.2 | 2024-08-07 | Builds the slide decks (newest release) |
| `reportlab` | 5.1.2 | 2026-11-25 | Builds the cheat sheet |
| `pygments` | 2.21.0 | 2026-08-17 | Syntax highlighting of code on slides |
| `pillow` | 13.0.0 | 2026-10-16 | Contact sheets of the slide renders |
| `pypdfium2` | 5.15.2 | 2026-11-09 | Renders PDF pages for the visual check |

## Architecture choices

- **Chat Completions only.** Cloud APIs, company gateways and inference servers all offer this
  interface, so switching between them changes only the settings. The Assistants API reached its
  sunset on 26 August 2026
  ([announcement](https://community.openai.com/t/assistants-api-beta-deprecation-august-26-2026-sunset/1354666))
  and is not used.
- **Settings in three layers.** A variable of the running process wins over `.env`, and `.env`
  wins over `course.env`. `course.env` names the endpoint and the models of the course and holds
  no secret; it only applies while neither of the other two names an endpoint, so a company
  endpoint is never mixed with the models of the course.
- **The key stays out of files.** In Colab the key is the secret `LLM_API_KEY`, on your own
  computer a line in the git-ignored `.env`. The session reads it into memory, never prints it
  and removes key-like text from every error message.
- **A client that adapts.** Models differ in what a request may contain. `pe_rag.llm` notices a
  rejected parameter, for example a temperature or a tool call together with reasoning, changes
  the request once per session and says so in one line.
- **In-process vector store in NumPy.** The corpus has 46 documents, which the plain pipeline of
  W2 cuts into 125 chunks, so an exact search takes well under a millisecond. No server, no
  Docker.
- **BM25, reciprocal rank fusion and filters in plain Python.** You can read every line of the
  retrieval you measure.
- **No RAG or agent framework.** The pipeline (`pe_rag.pipeline`) and the agent loop
  (`pe_rag.agent`) are short, plain functions. The theory deck shows where frameworks help.
- **Own small tracer.** `pe_rag.tracing` records steps, tokens and latency; the
  [OpenTelemetry semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
  are the route for production systems.
- **Offline mode.** `TRAINING_OFFLINE=1` answers from recorded responses in `data/cache/llm/` or,
  where none exist, from a labelled deterministic stand-in. The executed notebooks and all
  automatic checks of the material ran this way. The path to a live endpoint is tested against
  `tests/mock_endpoint.py`, a local server that is as strict as a reasoning model, and the
  compatibility report at the end of notebook 00 tries every feature against the real endpoint.

## Supported platforms

Google Colab needs only a current browser and a Google account. For your own computer, the ONNX
Runtime wheels decide where the offline mode runs natively.

| Platform | Supported | Note |
|---|---|---|
| Google Colab | Any current browser | The environment of the course |
| Windows 10 and 11 | x64 and ARM64 | PowerShell installer for uv |
| macOS | 14 or later on Apple silicon | No wheels for Intel Macs: use Colab or the devcontainer |
| Linux | x64 and ARM64 with glibc 2.28 or later | For example Ubuntu 20.04, Debian 11, RHEL 8 or later |
| Devcontainer | Any | `.devcontainer/` installs uv, the packages and the local model in GitHub Codespaces or another devcontainer host |
