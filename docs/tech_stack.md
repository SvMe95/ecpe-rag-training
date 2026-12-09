# Tech stack

The notebooks run in Google Colab against two models at OpenAI. After the course the same code
runs on your own computer, against another provider or against a model server in your own data
centre. This page lists what is used in each case and why.

How the versions were checked:

- **Google Colab.** Read on 2026-12-01 from the package list that Colab publishes for its runtime
  (repository `googlecolab/backend-info`, file `pip-freeze.txt`), and checked in a rehearsal
  run on the same day. The two differed in `numpy`. The list gives 2.1.3, while the rehearsal
  runtime brought 1.26.4. Colab updates the runtime without notice, and the first setup cell of
  every notebook adds only what is missing from the versions a session has. The LangChain
  packages were read from the same list on 2026-12-09, and the unit tests pass with exactly the
  versions of the table below.
- **Your own computer.** Verified on 2026-11-25 against PyPI, the LangChain packages on
  2026-12-09. Release dates are the upload dates of the release files. `uv.lock` pins every
  version, and `requirements.txt` holds the same versions for installations with pip.
- **Models.** Names, limits and list prices were read on 2026-11-30 from the provider's
  [model page](https://developers.openai.com/api/docs/models/gpt-6-luna),
  [embedding guide](https://developers.openai.com/api/docs/guides/embeddings) and
  [price list](https://developers.openai.com/api/docs/pricing). Check the prices again before
  you plan a budget.

## In the course: Google Colab

| Component | Version | Role in the course |
|---|---|---|
| Google Colab, free CPU runtime | Linux with Python 3.13.18 | The machine in a Google data centre that runs the notebooks, so nothing is installed on the laptop |
| `langchain`, `langchain-core` | 1.5.2 and 1.8.5, preinstalled | The building blocks of the course: documents, retrievers, prompts, chains and `create_agent` |
| `langgraph` | 1.2.25, preinstalled | Runs the agent as a graph of steps and pauses it until a person decides |
| `langchain-openai` | 1.8.5, added by the first setup cell | Chat model and embeddings of any OpenAI-compatible endpoint |
| `langchain-text-splitters` | 1.2.0, added by the first setup cell | Cuts the documents into chunks |
| `langchain-classic` | 1.1.0, added by the first setup cell | `EnsembleRetriever`, `MultiQueryRetriever`, `LLMListwiseRerank` and the cache of the embeddings |
| `openai` | 2.54.0, preinstalled | Used by `langchain-openai`. The session check reads one entry of the model list with it |
| `numpy` | 2.4.6, preinstalled (Colab's package list gives 1.26.4) | Used by pandas and matplotlib, and by the mock endpoint of the unit tests |
| `pandas` | 2.2.3, preinstalled | Tables in the walkthroughs |
| `matplotlib` | 3.10.0, preinstalled | The charts of the walkthroughs and the drawings of chain and agent |
| `python-dotenv` | 1.2.4, preinstalled | Reads the settings files `course.env` and `.env` |
| `pypdf` | 7.1.1, added by the first setup cell | Naive PDF text extraction, the parsing baseline |
| `pdfplumber` | 0.11.9, added by the first setup cell | Table-aware PDF parsing |
| `pdfminer.six`, `pypdfium2` | 20251230 and 5.15.2, added by the first setup cell | Used by pdfplumber |
| `python-docx` | 1.2.0, added by the first setup cell | DOCX parsing |

The installation adds nine packages, the eight above and the course package `pe_rag`, and
replaces none. `pe_rag.colab.install_packages` writes the list of installed packages into a
constraint file and passes it to pip, so every package of the runtime keeps its version. Without
the constraint, pip would choose pdfplumber 0.11.11, which needs a newer Pillow than Colab ships,
and langchain-openai 1.8.8, which needs a newer langchain-core. Replacing a package in use would
force a restart of the runtime. Both pdfplumber releases extract the same text from the 33 PDF
files of the corpus.

The package `langchain-community` is not used. Its maintainers archived it in June 2026, and
installing it in Colab would make pip try to replace NumPy. The course reads its documents with
its own loader (`pe_rag.ingestion.CorpusLoader`) and ranks with its own BM25 retriever
(`pe_rag.retrieval.BM25Retriever`), both built on the base classes of `langchain-core`.

Colab lists NumPy twice. Python loads NumPy 2.4.6, while a leftover entry without a file list
still gives 1.26.4, and pip reads that first entry, as does the version list of step S3. The
constraint file therefore takes the first entry of each package. With the version that Python
loads, pip tried to remove the leftover entry, failed and installed without the constraint, which
replaced Pillow (rehearsal of 3 December 2026).

`pyproject.toml` holds `pypdf` below 7.2: that release joins the cells of a table row in one line,
which changes what the naive parser of walkthrough W3 shows and the baseline numbers of W4. It
accepts `numpy` from 1.26 on: the code uses no feature of NumPy 2. A higher lower bound would make
pip try to replace the NumPy 1.26.4 that it sees in the runtime while the session has NumPy
loaded. The lower bounds of the LangChain packages are the versions of the Colab runtime, and
the upper bound 2 keeps the next major version out: LangChain promises no breaking change
within version 1.

## Models

| Model | Where it runs | Role | Notes |
|---|---|---|---|
| `gpt-6-luna` | OpenAI API | Generation, LLM-as-a-judge, the agent, in steps W3.5 and W3.6 the reranker `LLMListwiseRerank`, which sorts twenty candidates in one request, and in step W3.8 three search queries for a question | The low-priced, fast model of the GPT-6 family. It can reason before it answers. The course sets the reasoning effort to `none`, so answers arrive fast and tool calls work through Chat Completions. Standard price, read on 30 November and again on 2 December 2026: 0.10 USD per million input tokens and 0.50 USD per million output tokens. Batch and Flex processing cost half and answer more slowly. |
| `text-embedding-3-small` | OpenAI API | Embedding model, 1,536 dimensions | List price about 0.02 USD per million tokens. One indexing run of the corpus embeds about 24,000 tokens. |

The saved outputs of the notebooks in `notebooks/` and the values in `qa/eval_results.csv` come
from one run with these two models, the reference run. Without a key nothing runs except
notebook W0, which only reads files. The default reranker of the improved pipeline is a word
comparison in plain Python that needs no model.

The names of the two API models and their prices are settings in `course.env`, not code. Larger
embedding models score higher on public benchmarks such as
[MTEB](https://arxiv.org/abs/2210.07316), and a
[comparison of leaderboard models](https://modal.com/blog/mteb-leaderboard-article) advises a
benchmark on your own data: the test set of walkthrough W4 decides whether a change pays off. For
confidential data, serve an open-weight model on-premises with [vLLM](https://docs.vllm.ai/) or
the [llama.cpp server](https://github.com/ggml-org/llama.cpp) and set the four settings that
select the model service: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` and `EMBEDDING_MODEL`. The
embeddings then go to the same server unless `EMBEDDING_BASE_URL` sets another, so the chunks
no longer leave the company network during indexing.

A complete run of all seven notebooks sends about 200 chat requests and embeds about 240,000
tokens. Notebook W0 sends none. At the list prices above that is about six US cents per
participant, more than a third of it for the reranker with `gpt-6-luna` in step W3.6. The last
code cell of the walkthroughs W1 to W5 and of notebook 06 prints the requests, the tokens and the
estimated cost of the session.

## On your own computer

| Component | Version | Released | Role |
|---|---|---|---|
| Python | 3.14.10 | 2026-10-25 (release page on python.org, checked on 2026-11-29) | Runs all code and notebooks. Python 3.12 or later works, and `uv` installs 3.14. |
| uv | 0.13.10 | 2026-11-24 | Installs Python and the locked packages on Windows, macOS and Linux, without administrator rights |
| `langchain` | 1.5.3 | 2026-12-09 | `create_agent` and the middleware of the agent |
| `langchain-core` | 1.9.2 | 2026-12-07 | Documents, retrievers, prompts, chains, tools and callbacks |
| `langgraph` | 1.3.0 | 2026-12-08 | Runs the agent as a graph of steps |
| `langchain-openai` | 1.8.8 | 2026-12-07 | Chat model and embeddings of any OpenAI-compatible endpoint |
| `langchain-text-splitters` | 1.2.0 | 2026-11-23 | Cuts the documents into chunks |
| `langchain-classic` | 1.1.0 | 2026-11-23 | `EnsembleRetriever`, `MultiQueryRetriever`, `LLMListwiseRerank` and the cache of the embeddings |
| `openai` | 3.59.0 | 2026-11-24 | Used by `langchain-openai` and by the session check |
| `python-dotenv` | 1.2.4 | 2026-10-01 | Reads the settings from `.env` and `course.env` |
| `numpy` | 2.5.5 | 2026-11-15 | Used by pandas and matplotlib, and by the mock endpoint of the unit tests |
| `pandas` | 3.1.1 | 2026-11-04 | Tables in the walkthroughs |
| `matplotlib` | 3.11.2 | 2026-09-11 | The charts of the walkthroughs and the drawings of chain and agent |
| `pypdf` | 7.1.1 | 2026-11-18 | Naive PDF text extraction, the parsing baseline |
| `pdfplumber` | 0.11.11 | 2026-11-21 | Table-aware PDF parsing |
| `python-docx` | 1.2.0 | 2025-06-16 | DOCX parsing (newest release) |
| `jupyterlab` | 4.6.6 | 2026-11-06 | Notebook environment |
| `ipykernel` | 7.4.0 | 2026-09-29 | Python kernel for the notebooks |

The code runs with the versions of both tables: the unit tests pass with the Colab versions
(Python 3.13, langchain-core 1.8.5, langgraph 1.2.25, openai 2.54.0) and with the versions above
(Python 3.14, langchain-core 1.9.2, langgraph 1.3.0, openai 3.59.0).

## Build and quality tools (development group)

`pyproject.toml` sets `default-groups = ["dev", "notebook"]`, so `uv sync` also installs
these tools. `ruff` and `pytest` check any change you make to the code, and the other tools build the
course material. For a smaller installation run `uv sync --no-dev`, since the notebooks need none
of these tools.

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
  interface, so switching between them changes only the settings. `get_chat_model` keeps
  LangChain's `ChatOpenAI` on it, also for tool calls (`use_responses_api=False`). The Assistants
  API reached its sunset on 26 August 2026
  ([announcement](https://community.openai.com/t/assistants-api-beta-deprecation-august-26-2026-sunset/1354666))
  and is not used.
- **Settings in three layers.** A variable of the running process wins over `.env`, and `.env`
  wins over `course.env`. `course.env` sets the endpoint and the models of the course and holds
  no secret. It only applies while neither of the other two sets an endpoint, so a company
  endpoint is never mixed with the models of the course.
- **The key stays out of files.** In Colab the key is the secret `LLM_API_KEY`, on your own
  computer a line in the git-ignored `.env`. The session reads it into memory, never prints it
  and removes key-like text from every error message.
- **Fixed request settings.** `pe_rag.llm.get_chat_model` sets temperature 0, the reasoning
  effort of `course.env` and four retries when the endpoint asks to slow down. A model that
  rejects one of these settings answers with an error (400), and the session prints the reason
  the endpoint gives. `get_chat_model(temperature=None)` sends no temperature, and the setting
  `LLM_REASONING_EFFORT` in `.env` changes the reasoning effort.
- **LangChain components from maintained packages.** Loader, text splitters, embeddings, vector
  store, retrievers, reranker, prompt and chain come from `langchain-core`,
  `langchain-text-splitters`, `langchain-openai` and `langchain-classic`. The agent is
  `create_agent` of `langchain` with its middleware, and LangGraph runs it. Tutorials and other
  projects use the same names, which helps after the course. The course code adds what LangChain
  does not bring: the loader of the corpus, a BM25 retriever, metadata filters, the context
  header, the evaluation and the guards of the agent.
- **Vector store in memory.** LangChain's `InMemoryVectorStore` keeps the vectors in the Python
  process. The corpus has 46 documents, so an exact search over all chunks takes a few
  milliseconds and needs no server and no Docker container. `CacheBackedEmbeddings` keeps every
  vector in `data/cache/index`, so indexing the same chunks again costs no request.
- **BM25 and filters in plain Python.** You can read every line of the lexical ranking you
  measure. LangChain's `EnsembleRetriever` fuses it with the semantic search by reciprocal rank
  fusion.
- **Tracing with callbacks.** `pe_rag.tracing.Tracer` is a LangChain callback handler. It records
  the model calls, tool calls and checks of a run with tokens and latency, and nothing leaves the
  session: LangSmith, the hosted tracing service of LangChain, is not used. Production systems
  follow the
  [OpenTelemetry semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/).
- **One path, tested without a key.** Every model call goes to the endpoint of the settings.
  The unit tests and the automatic checks of the material run against `tests/mock_endpoint.py`,
  a local server that is as strict as a reasoning model and answers with a rule-based stand-in,
  so they need neither network nor key. The compatibility report (`pe_rag.compat`, run in any notebook
  cell) tries every feature against the real endpoint.

## Supported platforms

Google Colab needs only a current browser and a Google account. For your own computer, the
wheels of the locked packages decide where the code runs natively.

| Platform | Supported | Note |
|---|---|---|
| Google Colab | Any current browser | The environment of the course |
| Windows 10 and 11 | x64 and ARM64 | PowerShell installer for uv |
| macOS | 14 or later on Apple silicon | No wheels for Intel Macs: use Colab |
| Linux | x64 and ARM64 with glibc 2.28 or later | For example Ubuntu 20.04, Debian 11, RHEL 8 or later |
