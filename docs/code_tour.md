# Code tour

This tour lists the code behind each step of the walkthroughs, in the order of the steps. The
notebooks name these functions in the texts below their outputs and do not print them. Use the
tour to read a function on your own screen during a walkthrough, and after the course to read
the repository without a presenter.

Every function in the tables can be printed with its file and its current line numbers from any
notebook or Python session:

```python
from pe_rag.walkthrough import show_code

show_code("llm", "get_chat_model")  # module name, then function, class or Class.method
```

`show_code` reads the file without running it. Long definitions are cut after 40 lines, with a
note that gives the line where the rest continues. `max_lines=70` shows more.

## The package in reading order

The code in `src/pe_rag/` is built on LangChain, one module per pipeline step, with docstrings
and comments written for readers with limited Python experience. LangChain provides the common
parts: the chat model, the `Document`, text splitters, the vector store, retrievers, chains,
tools and the agent loop. The parts that carry the ideas of the course stay readable functions
of their own behind these interfaces, among them the parsers, the metadata filters, BM25, the
metrics, the tools and the guard rails of the agent. The course installs only maintained
LangChain packages, so `langchain-community` is not used.

| Module | Lines | What it does | First seen in |
|---|---|---|---|
| `config.py` | about 250 | Reads the settings from the environment, `.env` and `course.env` into one `Settings` object and finds the API key without ever printing it | Setup |
| `session.py` | about 50 | Starts a notebook session: finds the key and asks the endpoint whether it accepts it. Without a key, with a rejected key or without a connection it stops with a message that says what to do | Setup |
| `colab.py` | about 170 | Installs the course package into a Google Colab runtime and keeps every package that is already installed | Setup |
| `llm.py` | about 350 | `get_chat_model` builds every chat model of the course, LangChain's `ChatOpenAI` with the settings of `course.env`. `connection_arguments` reads endpoint, key, timeout and retries from the settings. The callback `UsageCounter` counts the tokens of every request for the cost estimate, and `explain_error` explains errors in plain words. At its end, `json_schema` for structured output and the fields of the deviation record of step W1.3 | Setup, W1 |
| `ingestion.py` | about 240 | Reads PDF, DOCX, Markdown and text files: a naive and a table-aware PDF parser and the loader `CorpusLoader`, which returns every document of the corpus as a LangChain `Document` | W0, W1, W3 |
| `chunking.py` | about 190 | The three chunking strategies as LangChain text splitters (`get_splitter`), the separators of structure-aware chunking and the context headers. `find_headings` lists the headings of a text for step W0.2. Two counters for step W3.2 find table rows without their header row and rows cut in two | W0, W2, W3 |
| `embeddings.py` | about 90 | The embedding model of the API as LangChain's `OpenAIEmbeddings` (`embedding_model`), wrapped in `CacheBackedEmbeddings` by `get_embeddings`, so that no text is embedded twice | W2 |
| `vectorstore.py` | about 80 | Builds LangChain's `InMemoryVectorStore` from the chunks and turns metadata filters into a function that the store applies before ranking | W2, W3 |
| `retrieval.py` | about 230 | BM25 as a LangChain retriever, semantic and hybrid search (`EnsembleRetriever`), the filters inferred from a question, the limit of chunks per document and the query rewriting of step W3.8 (`MultiQueryRetriever`) | W3 |
| `reranking.py` | about 120 | Scores the first candidates again with a word comparison (`LexicalReranker`, the default) or with the course model (`llm_reranker`, LangChain's `LLMListwiseRerank`, which sorts all candidates of a question in one request) | W3 |
| `generation.py` | about 130 | The system prompt and the prompt template `ANSWER_PROMPT`, the context blocks, the abstention sentence, the citation parser, `generate_answer` and the token estimate of step W0.4 | W0, W1, W2 |
| `pipeline.py` | about 160 | Puts the steps together from a configuration, `NAIVE` or `IMPROVED`: `retrieve`, `chain` (the whole query pipeline as one LangChain chain), `answer` and `answer_all`, which answers several questions at the same time with LangChain's `batch` | W2, W3, W4 |
| `evaluation.py` | about 530 | Test set, retrieval metrics and their averages (`summarise_retrieval`), the check whether the value of a reference answer reaches the model (steps W3.6, W4.2 and W4.4), the split into retrieval and generation errors of step W4.3, the order of the ablation table of step W4.4 (`ablation_order`), LLM-as-a-judge and judge validation, and the results file of step W4.6 | W0, W2, W3, W4 |
| `tools.py` | about 590 | The four agent tools as LangChain `StructuredTool` objects with their JSON schemas and, as a fifth tool, the statistics tool of step W5.7 (p-chart and test of two failure rates). The search tool accepts only the document types of the manifest (`DOC_TYPES`) | W5 |
| `agent.py` | about 440 | The agent of LangChain's `create_agent` with the guard rails as middleware: step limit, confirmation by a person, allowlist, injection screen and output check. `Agent.run` pauses for the confirmation and records the way of a run through the graph | W5 |
| `tracing.py` | about 170 | `Tracer`, a LangChain callback that records model calls, tool calls and the output check with status, time and tokens | W3, W5 |
| `walkthrough.py` | about 320 | `show_code`, the code viewer of this tour, and twelve small helpers of the cells: `section`, which prints a separator line between blocks of one output (W0 to W5), `ask_repeatedly`, `next_token_probabilities` and `with_temperature` (W1.2), `line_with` (W2.3), `show_lines` and `table_picture` (W3.1), `show_hits` (W3.3), `show_top` and `answer_chunk` (W3.5), `translate_questions` (W3.7) and `sentences_with` (W5.5) | all |
| `charts.py` | about 1,240 | The result charts of the walkthroughs in the colours of day 1: token lengths (W0.4), repeated answers and the first tokens at a chosen temperature (W1.2), ranking (W2.3), a chain or an agent as a graph with the way of one run (W2.4, W5.3), abstention threshold (W2.6), ranks before and after reranking (W3.5), the three rerankers (W3.6), hit rates in two languages (W3.7), error kinds (W4.3), ablation (W4.4), judge against reference (W4.5), the trace as a timeline (W5.3), and for the optional steps panels side by side (`plot_reasoning` in W1.6, `plot_long_context` in W2.7) and the p-chart of the failure rate per lot (W5.7) | W0 to W5 |
| `open_task.py` | about 200 | The check set of notebook 06 and its comparison loop: `show_answer` prints answer, citations and chunks, `check_assistant` grades evidence, correctness (with the judge of `evaluation.py`) and abstention per question for a pipeline, a LangChain chain or a function, `compare` and `by_type` put two or more assistants side by side | 06 |
| `compat.py` | about 360 | The compatibility report: tries every feature the course needs through LangChain against an endpoint, from chat and structured output to tool calls, the agent and embeddings, for instructors and for your own provider. No notebook calls it, run it in a cell after the setup cells | Setup |

The unit tests in `tests/` show how each function is meant to be called, for example
`tests/test_metrics.py` for the retrieval metrics.

## Setup

Every notebook starts with two setup cells. The README of the repository says how to store the
key as the Colab secret `LLM_API_KEY` beforehand.

| Cell | Code to open | What to look for |
|---|---|---|
| Setup 1 of 2 | `show_code("colab", "install_packages")` | In Colab the cell clones the repository and installs the packages. The list of installed packages becomes a constraint file, so pip adds what is missing, among it three LangChain packages, and replaces nothing that is in use. On your own computer the cell changes nothing. |
| Setup 2 of 2 | `show_code("session", "start_session")` | The session finds the key and asks the endpoint once whether it accepts it. A missing or rejected key or a failed connection stops the cell with `SessionError` and a message that says what to do. `show_code("config", "find_api_key")` shows the three places where the key is looked for. W0 sends no request and skips the check. |

`compatibility_report` in `compat.py` tries every feature the course needs against an endpoint.
An instructor runs it in any notebook after the setup cells with
`from pe_rag.compat import compatibility_report` and `print(compatibility_report())`.

## W0 The data set

Notebook `notebooks/00_dataset.ipynb`, five steps in 15 minutes, without an API key. It stands
between the setup and W1 and belongs to no theory module. Its steps quote the slide on the 46
documents before module T1 and slides of T1, T3 and T4.

| Step | Code to open | What to look for |
|---|---|---|
| W0.1 | `show_code("ingestion", "read_manifest")` | The list of documents in `data/corpus/manifest.csv`, one row per document with type, format, products, revision and the date from which it is valid. The first line, the notice on fictional data, is skipped. |
| W0.2 | `show_code("ingestion", "read_document")` | The file format chooses the parser. PDF files go to the table-aware parser, Word files keep their tables, and Markdown is read as it is. `find_headings` in `chunking.py` lists the headings of the text. The page of 8D-302-A shows a chart whose values per lot never reach the text. |
| W0.3 | `show_code("ingestion", "CorpusLoader.lazy_load")` | The loader of the corpus, a LangChain `BaseLoader`. It returns every document as a `Document` with the text in `page_content` and the fields of the document list in `metadata`, which every chunk inherits and the filters of W3 use. `is_current` comes from comparing the `valid_from` dates of all revisions of a document number with `COURSE_DATE`. |
| W0.4 | `show_code("generation", "count_tokens")` | An estimate of about four characters per token, computed without a request to the model. The whole corpus with the rules and one question comes to 18,518 tokens. `plot_token_lengths` in `charts.py` draws every document as a dot per type and the longest document against the prompt with all of them. |
| W0.5 | `load_testset` in `evaluation.py`, which step W4.1 shows | Each question with its type, reference answer and source documents, and the column `challenge`, which says what makes the question hard. |

## W1 Language model basics

Notebook `notebooks/01_llm_basics.ipynb`, theory module T1.

| Step | Code to open | What to look for |
|---|---|---|
| W1.1 | `show_code("llm", "get_chat_model")` | Every model call of the day goes to a model from this function: LangChain's `ChatOpenAI` with model, endpoint and reasoning effort from `course.env` and temperature 0. `invoke` takes the messages and returns an `AIMessage`, whose `usage_metadata` holds the tokens. The callback `UsageCounter` adds the tokens of every request for the cost cell. |
| W1.2 | `show_code("walkthrough", "ask_repeatedly")` | Sets the temperature with `model.bind` and sends the same question three times at once with `model.batch`. `plot_answers` in `charts.py` draws the answers as dots, equal texts in one colour. `next_token_probabilities` asks once for the five most likely first tokens (`logprobs` bound to the model), `with_temperature` rescales them for the slider, and `plot_next_token` draws them as bars. |
| W1.3 | `show_code("llm", "DEVIATION_FIELDS")`, then `show_code("llm", "json_schema")` | The five fields of the deviation record, each with its JSON type: `affected_units` is an integer, so the record carries 14 as a number. `json_schema` turns the fields into a schema in which `required` and `additionalProperties` allow these fields and no other, and `with_structured_output(..., method="json_schema", strict=True)` makes the model answer in it. The check that the lot ID of the record occurs in the note is one line of the notebook. |
| W1.4 | `show_code("ingestion", "load_documents")` | Reads the 46 documents listed in `data/corpus/manifest.csv` with `CorpusLoader`. The step prints two rows of the datasheet DS-002-B below the answers that the model gives without documents. |
| W1.5 | `show_code("generation", "ABSTAIN")` | The fixed sentence for missing information, defined once and written into the system prompt. |
| W1.6 | `show_code("llm", "UsageCounter")` | Optional, if time is left. The callback that LangChain calls after every answer. It reads input and output tokens from `usage_metadata` and, under `output_token_details`, the reasoning tokens, the hidden tokens a model spends with reasoning switched on. The step builds one model per reasoning effort with `get_chat_model(temperature=None, reasoning_effort=...)`. `plot_reasoning` in `charts.py` draws output tokens and latency side by side. |

## W2 A first RAG pipeline

Notebook `notebooks/02_first_rag.ipynb`, theory module T2.

| Step | Code to open | What to look for |
|---|---|---|
| W2.1 | `show_code("chunking", "chunk_documents")` | Hands the documents to the text splitter of the chosen strategy, which `get_splitter` returns, here LangChain's `CharacterTextSplitter` without a separator. Fixed-size chunks end where the character count is reached, even inside a table. Every chunk is a `Document` again, with the metadata of its document and an ID such as `DS-001-A#0`. |
| W2.2 | `show_code("embeddings", "get_embeddings")` | LangChain's `OpenAIEmbeddings` for the embedding model of the API, wrapped in `CacheBackedEmbeddings`, which keeps every vector under `data/cache/index`, so that no text is embedded twice. `add_documents` of the `InMemoryVectorStore` embeds the chunks and keeps the vectors in memory. |
| W2.3 | `similarity_search_with_score` of the vector store, named in the reading text | Compares the question vector with every chunk vector by cosine similarity and returns pairs of chunk and score. Without a filter, superseded revisions and other products are ranked like any other chunk. The filter of W3.3 removes them. `plot_ranking` in `charts.py` draws the ranking with superseded revisions in red. |
| W2.4 | `show_code("generation", "format_context")`, then `show_code("pipeline", "RagPipeline.chain")` | `ANSWER_PROMPT` is a `ChatPromptTemplate` with the rules as system message and the placeholders `context` and `question`. `format_context` writes the chunks as context blocks, each starting with its document ID. The operator `\|` joins prompt, model and `StrOutputParser` into a chain. `RagPipeline.chain` builds the whole query pipeline as one chain, retrieval included, and `plot_graph` in `charts.py` draws a chain from its `get_graph()`. |
| W2.5 | `show_code("evaluation", "citation_accuracy")` | The share of cited documents that the test set lists as relevant, `None` for an answer that cites nothing. |
| W2.6 | `show_code("generation", "generate_answer")` | Sends rules, context blocks and question through the chain of `answer_chain` at temperature 0 and extracts the citations. The notebook calls it only when the best retrieval score reaches a threshold, which the step reads from the scores of all 46 test questions. Below it, the small function `answer_or_abstain` of the step returns the fixed sentence. `plot_abstention` in `charts.py` draws the best score of every question against the threshold. |
| W2.7 | `estimate_cost` in `llm.py`, named in the reading text | Optional, if time is left. Turns input, output and embedding tokens into US dollars with the prices of `course.env`, the same function as in W1.1 and in the cost cell. The prompt with all documents is built in the cell itself, the RAG prompt with `ANSWER_PROMPT`. `plot_long_context` in `charts.py` draws tokens, latency and price per 1,000 questions. |

## W3 Better retrieval

Notebook `notebooks/03_better_retrieval.ipynb`, theory module T3.

| Step | Code to open | What to look for |
|---|---|---|
| W3.1 | `show_code("ingestion", "read_pdf_table_aware")` | Reads the tables of a page first and writes each row with all its cells, empty ones included, under the header row, so every value keeps its column. `table_picture` in `walkthrough.py` crops the table under a caption from the PDF page, so that the step shows the table as a picture first. |
| W3.2 | `show_code("chunking", "STRUCTURE_SEPARATORS")`, then `show_code("chunking", "add_context_header")` | The separators of structure-aware chunking, in the order LangChain's `RecursiveCharacterTextSplitter` tries them: before a heading, between paragraphs and only then between two table rows. `add_context_header` adds document, product and revision to the text of every chunk. The second cell counts with `table_rows_without_header` and `table_rows_cut` how many table rows each of the three strategies separates from their header row or cuts in two: the fixed chunks of W2, LangChain's `RecursiveCharacterTextSplitter` with its default separators and the chunks along headings. |
| W3.3 | `show_code("vectorstore", "matches_filters")` | Checks the metadata of a chunk, for example the product and whether the revision is current. `metadata_filter` turns the filters into a function that the `InMemoryVectorStore` applies to every chunk before ranking. |
| W3.4 | `show_code("retrieval", "hybrid_retriever")` | LangChain's `EnsembleRetriever` runs semantic search and BM25 and fuses their ranks with reciprocal rank fusion. `BM25Retriever` wraps the `BM25Index` of the course as a LangChain retriever, because the BM25 retriever of LangChain belongs to a package that is no longer maintained. `EnsembleRetriever`, the reranker of W3.5 and the retriever of W3.8 come from the package `langchain-classic`. The ranks are those of chunks, so a document can drop when the two methods find different chunks of it. |
| W3.5 | `show_code("reranking", "llm_reranker")`, then `show_code("reranking", "rerank")` | `llm_reranker` builds LangChain's `LLMListwiseRerank`, which lets the course model sort all twenty candidates of a question in one request, with a prompt that LangChain brings along. `rerank` applies a reranker and catches a model answer that gives a number twice or an unknown number. The default of `get_reranker()` is `LexicalReranker`, a word comparison in the same file. `show_top` and `answer_chunk` in `walkthrough.py` print the first five hits and find the chunk with the answer, and `plot_rerank` in `charts.py` joins the ranks of each chunk in the three rankings with a line, the chunk with the answer in green. |
| W3.6 | `show_code("pipeline", "RagPipeline.retrieve")` | The order of the improved retrieval: filters, hybrid search, reranking and the limit of two chunks per document. The step builds the pipeline without a reranker, with `get_reranker()` and with `RagPipeline(IMPROVED, reranker=llm_reranker(...))`, and `count_values_in_context` in `evaluation.py` counts over the test set how often the value of the reference answer reaches the model. A `Tracer` from `tracing.py`, given to the model of the reranker as a callback, notes tokens and seconds of every reranking request. `evaluate_retrieval(..., workers=8)` sends eight questions at once. `plot_rerankers` in `charts.py` draws MRR, values in context, tokens and seconds of the three variants side by side. |
| W3.7 | `show_code("walkthrough", "translate_questions")` | A chain of prompt and model with structured output asks the course model once for German versions of all test questions and checks that as many come back as went in. The step scores semantic search, BM25 and hybrid search in both languages with `hit_rate_at_k`, and `plot_languages` in `charts.py` draws the hit rates side by side. |
| W3.8 | `show_code("retrieval", "rewriting_retriever")` | Optional, if time is left. Builds LangChain's `MultiQueryRetriever` around the hybrid search of W3.4. The model writes three search queries with the prompt that LangChain brings along, the question itself is the fourth, and the retriever returns every chunk that one of the four searches found once, in no particular order. The step prints the rank of 8D-303-A for every query and orders the union with the LLM reranker of W3.5. |

## W4 Evaluation

Notebook `notebooks/04_evaluation.ipynb`, theory module T4.

| Step | Code to open | What to look for |
|---|---|---|
| W4.1 | `show_code("evaluation", "load_testset")` | Reads `data/eval/testset.csv`. Every question lists its relevant documents. |
| W4.2 | `show_code("evaluation", "evaluate_retrieval")` | Computes hit rate, recall@k, MRR, nDCG and the revision check `superseded_first` per answerable question: whether another revision of a source document ranks above every relevant source. For the 26 questions whose reference answer starts with a value, `value_in_context` checks whether that value with its unit stands in one of the five passages from a relevant document. Each metric is a short, tested function, and `summarise_retrieval` averages them. |
| W4.3 | `show_code("evaluation", "split_errors")` | Sorts every answer to a value question into four kinds: number named, retrieval error (the row with the value was not among the five chunks), generation error (it was, but the answer misses the value) and number named without the value row. `value_in_answer` compares the number only, so „Zahl genannt“ in the chart does not prove a correct answer. `plot_error_split` in `charts.py` draws the four counts per pipeline as a table of four fields. |
| W4.4 | `show_code("pipeline", "PipelineConfig")` | All settings of a pipeline in one place. `with_changes` copies a configuration with one setting changed, which the step does for seven settings in turn. `ablation_order` in `evaluation.py` sorts the variants by the value in context, then the revision check and the MRR, and `plot_ablation` in `charts.py` draws the value in context and the change of the MRR in that order. |
| W4.5 | `show_code("evaluation", "load_judge_items")`, then `show_code("evaluation", "cohen_kappa")` | `load_judge_items` reads the twelve example answers and turns the passage of each into a `Document`, as retrieval would return it. `cohen_kappa` measures the agreement between the judge and the reference grades, corrected for chance. `judge_answer` in the same file sends the grading prompt with a JSON schema for the two grades. `plot_agreement` in `charts.py` draws judge and reference as a table of four fields. |
| W4.6 | `show_code("evaluation", "write_results")` | Optional, if time is left. Writes the average metrics of each configuration with the embedding model, the reranker and the notebook that produced them. The step reads the reference run from `qa/eval_results.csv` with `read_results`, saves the run of the session as `eval_results_this_run.csv` and prints both runs with their difference per metric. |

## W5 Agentic RAG

Notebook `notebooks/05_agentic_rag.ipynb`, theory module T5.

| Step | Code to open | What to look for |
|---|---|---|
| W5.1 | `show_code("tools", "connect_read_only")`, then `show_code("tools", "make_tool")` | Opens the database with `mode=ro`, so that SQLite refuses every write, whatever the model asks for. `get_lot_test_results` validates the lot ID before it reads. `make_tool` joins a function, its description and the JSON schema of its arguments into a LangChain `StructuredTool`. `invoke` runs a tool without a model, and `tool_schemas` shows the definitions that the model receives. |
| W5.2 | `show_code("agent", "build_agent")` | Builds the agent with LangChain's `create_agent` from the model, the tools of the allowlist and the guard rails as middleware. `ModelCallLimitMiddleware` ends the run after six model calls, `HumanInTheLoopMiddleware` pauses before the ticket tool, `ToolGuard` screens every tool result, and `OutputCheck` runs `check_output` on the final answer and adds a warning note when it cites no source. `run.messages` holds the messages of the run: the question, the tool calls of the model, the tool results and the answer. |
| W5.3 | `show_code("tracing", "Tracer.on_llm_end")` | `Tracer` is a LangChain callback. LangChain calls `on_llm_end` after every model call and `on_tool_end` after every tool, and the tracer writes one row each with inputs, output, status, duration and tokens. `save_jsonl` writes the rows to a file, and `plot_trace` in `charts.py` draws them as a timeline. `plot_graph` draws the graph of the agent from `get_graph()` with the way of the run, `run.path`. |
| W5.4 | `show_code("agent", "Agent.run")` | Runs the agent and records the nodes it passes. When `HumanInTheLoopMiddleware` pauses before a tool that needs a person, the checkpointer keeps the state of the run, the confirmer decides, and `Command(resume=...)` continues the run with the decision. `PresetConfirmer` decides in code for the notebook. `ask_in_console` asks the person at the keyboard, which the variation of the step does. Without keyboard input it declines the call. |
| W5.5 | `show_code("agent", "ToolGuard.wrap_tool_call")` | `create_agent` receives only the tools of the allowlist. If the model requests another tool anyway, `ToolGuard` blocks the call before it runs and tells the model so. The same method passes the confirmation flag of a ticket and screens every tool result. |
| W5.6 | `show_code("agent", "screen_for_injection")` | Removes instruction-like text from every string of a tool result before the model sees it, but only in the known phrasings of `INJECTION_PATTERNS`. The step also screens a reworded line, which passes. |
| W5.7 | `show_code("tools", "analyse_failure_rates")` | Optional, if time is left. Reads the failures of one test step per lot read-only, puts each lot against the 3-sigma upper control limit of a p-chart and, with a change date, compares the lots before and after with a two-proportion z-test (`_two_rates`), once without the lots out of control. `register_failure_rate_tool` offers it to the agent, `plot_p_chart` in `charts.py` draws the chart. |

## After the course

Notebook 06 gives an open task in three stages. Its variant can be a changed `RagPipeline`, a
LangChain chain or a function that takes the question. `check_assistant` in `open_task.py` runs
the ten questions of `data/eval/checkset.csv` through it. It takes an `Answer` with text and
chunks, as `RagPipeline.answer` returns it, or a dictionary with the answer text under `answer`
and the chunks under `context`.

The section "Weiterführend" at the end of each walkthrough notebook suggests what to build next,
from your own test questions to a new tool. `docs/glossary.md` explains the terms.
