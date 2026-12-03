# Code tour

This tour lists the code that each afternoon walkthrough opens, in the order of its steps. Use it
during the walkthroughs to find a function on your own screen, and after the course to read the
repository without a presenter.

Every function in the tables can be printed with its file and its current line numbers from any
notebook or Python session:

```python
from pe_rag.walkthrough import show_code

show_code("llm", "LLMClient.chat")  # module name, then function, class or Class.method
```

`show_code` reads the file without running it. Long definitions are cut after 40 lines, with a
note that names the line where the rest continues; `max_lines=70` shows more.

## The package in reading order

All code is plain Python in `src/pe_rag/`, one module per pipeline step, with docstrings and
comments written for readers with limited Python experience.

| Module | Lines | What it does | First seen in |
|---|---|---|---|
| `config.py` | about 270 | Reads the settings from the environment, `.env` and `course.env` into one `Settings` object and finds the API key without ever printing it | Setup |
| `session.py` | about 90 | Starts a notebook session: finds the key, asks the endpoint whether it accepts it, and decides between live and offline | Setup |
| `colab.py` | about 180 | Installs the course package into a Google Colab runtime and keeps every package that is already installed | Setup |
| `llm.py` | about 630 | The only client for model calls: live endpoint, response cache or offline stand-in. It adapts once per session to what the endpoint accepts, counts tokens for the cost estimate and explains errors in plain words. At its end, the JSON schema format of structured output and the fields of the deviation record of step W1.3 | Setup, W1 |
| `offline_stub.py` | about 530 | The deterministic stand-in that answers without an endpoint; every text answer starts with `[OFFLINE STUB]`, and every reply reports the source `stub` | W1 |
| `ingestion.py` | about 270 | Reads PDF, DOCX, Markdown and text files: a naive and a table-aware PDF parser, and `Document.from_file` for a file of your own | W1, W3, W6 |
| `chunking.py` | about 300 | Fixed-size, recursive and structure-aware chunking, context headers; long tables are split between rows and keep their header row | W2, W3 |
| `embeddings.py` | about 190 | Turns texts into vectors with the embedding model of the API or, offline, with the local ONNX model, and keeps every vector so that no text is embedded twice | W2 |
| `vectorstore.py` | about 110 | Keeps the vectors in memory, searches them and applies metadata filters | W2, W3 |
| `retrieval.py` | about 230 | BM25, hybrid search, reciprocal rank fusion and the query rewriting of step W3.7 | W3 |
| `reranking.py` | about 120 | Scores the first candidates again with a cross-encoder or a lexical fallback | W3 |
| `generation.py` | about 100 | The system prompt, the prompt assembly, the abstention sentence and the citation parser | W1, W2 |
| `pipeline.py` | about 130 | Puts the steps together from a configuration: `NAIVE` and `IMPROVED`; takes documents of your own as `extra_documents` | W2, W3, W4, W6 |
| `evaluation.py` | about 330 | Test set, retrieval metrics, the results file and chart of step W4.3, LLM-as-a-judge and judge validation | W2, W4, W6 |
| `tools.py` | about 480 | The four agent tools with their JSON schemas, and the read-only deviations tool that step W6.3 adds as a fifth tool | W5, W6 |
| `agent.py` | about 320 | The agent loop with allowlist, confirmation, step limit, injection screen and output check | W5 |
| `tracing.py` | about 100 | Records model calls, tool calls and the output check with status, time and tokens | W5 |
| `checks.py` | about 30 | The checkpoint helper of the notebooks | all |
| `walkthrough.py` | about 80 | `show_code`, the code viewer used in the notebooks | all |
| `compat.py` | about 410 | The compatibility report: tries every feature the course needs against an endpoint, for instructors and for your own provider | Setup |
| `download_models.py` | about 120 | Downloads the local embedding model for the offline mode and, with `--with-reranker`, the cross-encoder | after the course |

The unit tests in `tests/` show how each function is meant to be called, for example
`tests/test_metrics.py` for the retrieval metrics.

## Setup

Notebook `notebooks/00_setup_check.ipynb`, the first 25 minutes of the afternoon.

| Step | Code to open | What to look for |
|---|---|---|
| S1 | none: the cell itself is the code | The computer that answers is a rented Linux machine in a data centre, not your laptop. |
| S2 | none: `git clone` is a shell command | The repository holds text only: code, documents and notebooks, no models. |
| S3 | `show_code("colab", "install_packages")` | The list of installed packages becomes a constraint file, so pip adds what is missing and replaces nothing that is in use. |
| S4 | `show_code("session", "start_session")` | The session finds the key, asks the endpoint once whether it accepts it and falls back to the offline mode otherwise. `show_code("config", "find_api_key")` shows the three places where the key is looked for. |
| S5 | none in the notebook; `show_code("llm", "LLMClient.chat")` shows the method behind the checks | Four of the five checks send one request each; the reply names its source, the model, the time and the tokens. Check 5 builds its response format with `json_schema_format` of the same file, which step W1.3 shows. |

## W1 Language model basics

Notebook `notebooks/01_llm_basics.ipynb`, theory module T1.

| Step | Code to open | What to look for |
|---|---|---|
| W1.1 | `show_code("llm", "LLMClient.chat")` | Every model call of the day goes through this one method. Its arguments are the messages, the temperature, an optional response format and optional tools; the result names its source: live endpoint, response cache or offline stand-in. |
| W1.2 | the same method | The temperature is one argument, passed to the provider unchanged. If a model does not accept it, the client leaves it out and prints a line that starts with `Note:`. |
| W1.3 | `show_code("llm", "DEVIATION_FIELDS")`, then `show_code("llm", "json_schema_format")` | The five fields of the deviation record, each with its JSON type: `affected_units` is an integer, so the record carries 14 as a number. `json_schema_format` wraps the fields into the `response_format` argument of `chat`, where `required` and `additionalProperties` allow these fields and no other. The check that the lot ID of the record occurs in the note is one line of the notebook. |
| W1.4 | `show_code("ingestion", "load_documents")` | Reads the 46 documents listed in `data/corpus/manifest.csv`. The step prints two rows of the datasheet DS-002-B below the answers that the model gives without documents. |
| W1.5 | `show_code("generation", "ABSTAIN")` | The fixed sentence for missing information, defined once and written into the system prompt. |

## W2 A first RAG pipeline

Notebook `notebooks/02_first_rag.ipynb`, theory module T2.

| Step | Code to open | What to look for |
|---|---|---|
| W2.1 | `show_code("chunking", "chunk_documents")` | Hands each document to the chosen strategy; fixed-size chunks cut where the character count ends, even inside a table. |
| W2.2 | `show_code("vectorstore", "VectorStore.add")` | Embeds the chunks and keeps the vectors in a matrix in memory. `get_embedder` in `embeddings.py` chooses the embedding model of the API or, offline, the local model. |
| W2.3 | `show_code("vectorstore", "VectorStore.search")` | Compares the question vector with every chunk vector by cosine similarity and applies optional filters. Without a filter, superseded revisions and other products are ranked like any other chunk; the filter of W3.3 removes them. |
| W2.4 | `show_code("generation", "build_messages")`, then `show_code("pipeline", "RagPipeline.answer")` | `build_messages` puts the rules, the passages, each starting with its document ID, and the question into one prompt. `RagPipeline.answer` runs the query pipeline in one call, retrieve and then `generate_answer`; W3.6 and W6.1 use it. |
| W2.5 | `show_code("evaluation", "citation_accuracy")` | The share of cited documents that the test set lists as relevant. |
| W2.6 | `show_code("generation", "generate_answer")` | Asks the model at temperature 0 and extracts the citations. The notebook calls it only when the best retrieval score reaches a threshold, which the step reads from the scores of all 46 test questions; below it, the small function `answer_or_abstain` of the step returns the fixed sentence. |

## W3 Better retrieval

Notebook `notebooks/03_better_retrieval.ipynb`, theory module T3.

| Step | Code to open | What to look for |
|---|---|---|
| W3.1 | `show_code("ingestion", "read_pdf_table_aware")` | Reads the tables of a page first and writes each row with all its cells, empty ones included, under the header row, so every value keeps its column. |
| W3.2 | `show_code("chunking", "add_context_header")` | Adds document, product and revision to the text of every chunk. |
| W3.3 | `show_code("vectorstore", "matches_filters")` | Checks the metadata of a chunk, for example the product and whether the revision is current, before it is ranked. |
| W3.4 | `show_code("retrieval", "HybridRetriever")` | Runs the dense search and BM25, then fuses their ranks. The ranks are those of chunks, so a document can drop when the two methods find different chunks of it, as in Q19. |
| W3.5 | `show_code("reranking", "rerank")` | Scores every candidate again and keeps the best `top_n`. |
| W3.6 | `show_code("pipeline", "RagPipeline.retrieve")` | The order of the improved retrieval: filters, hybrid search, reranking. |
| W3.7 | `show_code("retrieval", "reciprocal_rank_fusion")` | Each list votes with its ranks; no score calibration between lists is needed. `rewrite_query` in the same file asks the model for three search queries with a JSON schema; the question itself stays in the fusion as a fourth list. The step scores the vague question and the fused list with `recall_at_k` and `reciprocal_rank` of `evaluation.py`. |

## W4 Evaluation

Notebook `notebooks/04_evaluation.ipynb`, theory module T4.

| Step | Code to open | What to look for |
|---|---|---|
| W4.1 | `show_code("evaluation", "load_testset")` | Reads `data/eval/testset.csv`; every question names its relevant documents. |
| W4.2 | `show_code("evaluation", "evaluate_retrieval")` | Computes hit rate, recall@k, MRR, nDCG and the revision check `superseded_first` per answerable question: whether another revision of a source document ranks above every relevant source. Each metric is a short, tested function. |
| W4.3 | `show_code("evaluation", "reciprocal_rank")` | One over the rank of the first relevant document: a source that moves from rank 2 to rank 1 adds 0.5 for its question. The step reads the reference run of the slides from `qa/eval_results.csv` with `read_results`, saves a live run in a file of its own with `write_results` and draws both with `plot_comparison`. |
| W4.4 | `show_code("pipeline", "PipelineConfig")` | All settings of a pipeline in one place; `with_changes` copies a configuration with one setting changed, which the step does for seven settings in turn. |
| W4.5 | `show_code("evaluation", "load_judge_items")`, then `show_code("evaluation", "cohen_kappa")` | `load_judge_items` reads the twelve example answers and turns the passage of each into the search hit that the judge reads. `cohen_kappa` measures the agreement between the judge and the reference grades, corrected for chance. `judge_answer` in the same file sends the grading prompt with a JSON schema for the two grades. |

## W5 Agentic RAG

Notebook `notebooks/05_agentic_rag.ipynb`, theory module T5.

| Step | Code to open | What to look for |
|---|---|---|
| W5.1 | `show_code("tools", "get_lot_test_results")` | Validates the lot ID and opens the database read-only, whatever the model asks for. |
| W5.2 | `show_code("agent", "Agent.run")` | The loop ends when the model answers without a tool call or at the step limit; `_run_tool` checks allowlist and confirmation and screens every result, and `_record_tool_call` adds the call to the trace and to the steps of the run. `_finish` runs `check_output` on the final answer and adds a warning note when it names no source. |
| W5.3 | `show_code("tracing", "Tracer.record")` | One row per model call, tool call and output check, with inputs, output, status, duration and tokens; `save_jsonl` writes the rows to a file. |
| W5.4 | `show_code("agent", "PresetConfirmer")` | The confirmation is decided in code; in a live setting `ask_in_console` asks the person. |
| W5.5 | `show_code("agent", "Agent.__init__")` | The allowlist is an argument of the agent: least privilege in one line. |
| W5.6 | `show_code("agent", "screen_for_injection")` | Removes instruction-like text from every string of a tool result before the model sees it, but only in the known phrasings of `INJECTION_PATTERNS`; the modify cell shows a reworded line that passes. |

## W6 Your own use case

Notebook `notebooks/06_capstone.ipynb`, theory module T6.

| Step | Code to open | What to look for |
|---|---|---|
| W6.1 | `show_code("ingestion", "Document.from_file")` | Any PDF, DOCX, Markdown or text file becomes a document; the file name becomes its ID, and the metadata stays neutral. `RagPipeline` takes such documents as `extra_documents` and indexes them together with the corpus. |
| W6.2 | `show_code("evaluation", "evaluate_retrieval")` | The function of W4: every question that names its source documents is searched and scored; questions without sources are skipped. |
| W6.3 | `show_code("tools", "get_deviations")`, then `show_code("tools", "register_deviations_tool")` | The new function checks its lot ID with `LOT_ID_PATTERN`, as `get_lot_test_results` does, opens the database read-only and passes the lot ID to the query as a parameter. `register_deviations_tool` puts it into a `ToolSpec` with a description and a JSON schema of its one parameter and adds it to `TOOLS`: name, function, description, schema and whether a person must confirm are everything the agent needs to offer a new tool. |

## After the course

The "Going further" section at the end of each notebook suggests what to build next, from your
own test questions to a new tool. `docs/glossary.md` explains the terms, and the appendix of the
theory deck repeats the most important ones.
