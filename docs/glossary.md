# Glossary

These are the terms of the course, used in the same way in the theory deck, the walkthrough deck,
the notebooks and the documentation. Where a term has common variants, the table "Preferred terms" at
the end shows the form we use and the forms we avoid. The package uses British spelling (behaviour,
optimise, colour); code identifiers keep the names of their libraries.

## Language models

| Term | Meaning in this course |
|---|---|
| Language model, LLM | A neural network that predicts the next token of a text. Large language models (LLMs) have billions of parameters and are trained on very large text collections. |
| Token | The unit a model reads and writes: a word, part of a word or a punctuation mark. In English, one token is about four characters. |
| Tokeniser | The component that splits text into tokens and maps each token to a number. |
| Context window | The maximum number of tokens a model processes in one request, prompt and answer together. |
| Knowledge cutoff | The date after which a model has seen no training data. Company documents are never part of that knowledge. |
| Pre-training | The first training phase: next-token prediction on a very large text collection. |
| Post-training | The later training phases (instruction tuning, preference optimisation) that turn a pre-trained model into an assistant. |
| Fine-tuning | Further training on own examples to change behaviour, format or style. It is not the right tool for facts that change. |
| Reasoning model | A model trained to work through intermediate steps before it answers, so it spends more compute at answer time. |
| Temperature | A sampling setting: 0 gives the most likely tokens and stable answers, higher values give more varied answers. |
| Structured output | An answer that follows a given JSON schema so that software can process it. |
| System prompt | The instruction at the start of a conversation that sets the rules for every answer. |
| Hallucination | A fluent statement that is not supported by facts or by the given sources. |
| Open-weight model | A model whose weights can be downloaded and run on own hardware. |
| Proprietary model | A model that is only available as a service of its provider. |
| Inference server | Software that serves a model through an API, for example vLLM or the llama.cpp server. |
| On-premises | Operated on hardware the company runs itself, as opposed to a cloud service. |
| OpenAI-compatible API | The Chat Completions and embeddings interfaces that most providers and inference servers offer; the course code uses only these. |

## Retrieval-augmented generation

| Term | Meaning in this course |
|---|---|
| Retrieval-augmented generation, RAG | Answering a question from documents that are retrieved at answer time and passed to the model as context. |
| Indexing pipeline | Parse, chunk, embed and store the documents. It runs when documents change. |
| Query pipeline | Retrieve, rerank, assemble the prompt and generate. It runs for every question. |
| Parsing | Turning a PDF, DOCX or Markdown file into text. Table-aware parsing keeps each table row with its column headers. |
| Chunk | A passage of a document that is indexed and retrieved as one unit. |
| Chunking | Splitting documents into chunks: fixed-size (by character count), recursive (at paragraph and sentence boundaries) or structure-aware (at headings and table borders). |
| Context header | A short line in front of each chunk with document ID, title, document type, product and revision, so that retrieval and the model know where the chunk comes from. |
| Metadata | Fields stored with each chunk, such as product, document type, revision and status. |
| Metadata filter | A condition on metadata, for example "product SH1200 and status current", applied before ranking. |
| Revision | A version of a controlled document. The current revision replaces all superseded ones. |
| Embedding | A vector of numbers that represents the meaning of a text. |
| Embedding model | The model that computes embeddings. With the API key of the course it is text-embedding-3-small from the OpenAI API, with 1,536 numbers per text; the offline mode uses all-MiniLM-L6-v2, run locally with ONNX Runtime, with 384 numbers per text. |
| Cosine similarity | The similarity of two embeddings: 1 for the same direction, around 0 for unrelated texts. |
| Vector store | The component that keeps embeddings with their chunks and finds the nearest ones for a query. Here it is a small in-process NumPy implementation. |
| Approximate nearest neighbour search | A fast search that finds almost all of the nearest vectors, for example with an HNSW graph. It matters for millions of chunks, not for this corpus. |
| HNSW | Hierarchical navigable small world: a graph index for approximate nearest neighbour search, used by most vector stores for large collections. |
| Dense retrieval | Search by embedding similarity, that is by meaning. |
| BM25 | A lexical ranking function that scores exact term matches, weighted by how rare a term is and by document length. |
| Hybrid search | Dense retrieval and BM25 combined, here with reciprocal rank fusion. |
| Reciprocal rank fusion, RRF | Merging ranked lists by adding 1 / (k + rank) for each document, so that the scores of different methods need not be comparable. |
| Reranker | A model that reads the question and one candidate passage together and scores their relevance, usually a cross-encoder. |
| Reranking | Reordering the retrieved candidates with a reranker before the top passages go to the model. |
| Cross-encoder | A model that encodes question and passage together. It ranks more accurately than embeddings but is too slow to search a whole corpus. |
| Lexical fallback reranker | The reranker the package uses when the cross-encoder is not downloaded. It scores term overlap and names itself in every output. |
| Query transformation | Rewriting a question before retrieval, for example by splitting it, expanding abbreviations or writing a hypothetical answer (HyDE). |
| Prompt assembly | Putting instructions, retrieved context and question into the prompt in a fixed order. |
| Grounded answer | An answer that states only what the retrieved context supports. |
| Citation | A reference in the answer to the document ID and revision that support a statement. |
| Abstention | Answering "the documents do not contain this information" instead of guessing. |

## Evaluation

| Term | Meaning in this course |
|---|---|
| Test set | Questions with reference answers, question types and the IDs of their source documents. Here `data/eval/testset.csv` with 46 items. |
| Reference answer | The answer an expert accepts as correct for a test question. |
| Question type | The category of a test question: factual_table, multi_doc, procedural, revision_sensitive, unanswerable or variant_disambiguation. |
| Unanswerable question | A test question whose answer is not in the corpus. The correct response is abstention. |
| Hit rate@k | Share of questions for which at least one relevant document is among the top k results. |
| Recall@k | Share of the relevant documents of a question that appear among the top k results, averaged over all questions. |
| MRR | Mean reciprocal rank: the average of 1 / rank of the first relevant document. |
| nDCG@k | Normalised discounted cumulative gain: rewards relevant documents near the top of the ranking. |
| Superseded first | A metric added in this package: the share of questions where another revision of a relevant document ranks above every relevant one. Recall cannot see this error. |
| Faithfulness | Whether every statement of an answer is supported by the retrieved context. |
| Answer relevance | Whether the answer addresses the question that was asked. |
| Correctness | Whether the answer agrees with the reference answer. |
| Citation accuracy | Share of the cited documents that are relevant to the question. |
| LLM-as-a-judge | A language model that grades answers against a rubric. It must be validated against human labels before its grades are trusted. |
| Cohen's kappa | Agreement between two raters corrected for chance: 1 is perfect agreement, 0 is chance level. |
| Offline evaluation | Evaluation on a fixed test set before a release. |
| Online evaluation | Monitoring the quality of real use, for example with user feedback and sampled expert reviews. |
| Regression test | A test that reruns the test set after each change and fails when quality drops. |
| Tracing | Recording every step of a request (retrieval, prompts, tool calls, tokens, latency) so that failures can be explained. |

## Agents

| Term | Meaning in this course |
|---|---|
| Tool calling | The model requests a function call with JSON arguments; the application decides whether to run it and returns the result. |
| Tool | A function with a name, a description and a JSON schema that the model may request. |
| Agent | A system in which the model decides which tools to call, and in which order, until it can answer. |
| Agent loop | The repeated cycle of plan, act (tool call) and observe (tool result). |
| Workflow | A fixed sequence of steps defined in code. It is the better choice where the process is known. |
| Allowlist | The list of tools an agent may use. Requests for any other tool are refused. |
| Human confirmation | A step in which a person approves or declines an action before it runs, here the quality ticket draft. |
| Step limit | The maximum number of loop iterations before the agent must stop. |
| Output check | A check in code of the agent's final answer: an answer that names no document or lot ID and is not the refusal sentence is flagged with a warning note. |
| Trace | The record of one agent run: one row per model call, tool call and check, with inputs, output, status, duration and tokens. |
| Indirect prompt injection | Instructions hidden in a document or tool result that try to make the model act against its rules. |
| Model Context Protocol, MCP | An open protocol that standardises how assistants connect to tools and data sources. |
| Multi-agent system | Several agents with separate roles that pass work to each other. |

## Governance

An overview for orientation, not legal advice; theory module T6 names the legal texts and their
dates.

| Term | Meaning in this course |
|---|---|
| AI Act | Regulation (EU) 2024/1689, the EU law on AI systems. Its duties apply in stages from February 2025 to August 2028; most document assistants are not high-risk. |
| High-risk AI system | An AI system covered by Annex I or Annex III of the AI Act. It must meet strict duties, among them risk management, data quality, logging and human oversight. |
| Annex I (AI Act) | The list of EU product laws, such as those for machinery. AI that is a safety component of such a product, or the product itself, is high-risk when the product needs a third-party conformity assessment; these duties apply from 2 August 2028. |
| Annex III (AI Act) | The list of stand-alone uses that are high-risk, such as recruitment, education or the operation of critical infrastructure; these duties apply from 2 December 2027. |
| Digital Omnibus on AI | Regulation (EU) 2026/1744, which moved the high-risk dates of the AI Act to December 2027 and August 2028. |
| GDPR | Regulation (EU) 2016/679 on personal data. Names in logs and stored questions are personal data. |
| Works council | The elected staff representation of a German company. Under § 87 BetrVG it must consent to technical systems that can monitor employees, such as a log of their questions. |
| Data Act | Regulation (EU) 2023/2854 on access to the data of connected products, such as machines; it applies from September 2025. |
| NIS2 | Directive (EU) 2022/2555 on cybersecurity. Manufacturers of electronic and electrical products can be in scope and then need security measures and incident reporting. |

## Course infrastructure

| Term | Meaning in this course |
|---|---|
| Google Colab | The browser service of Google in which the afternoon runs. Each notebook gets a runtime, a rented computer in a Google data centre that starts empty: the setup cells copy the course code onto it and install the packages. |
| Colab secret | A value stored in the Colab account and handed to a notebook only on request. The key of the course lives in the secret `LLM_API_KEY`, so it never appears in a notebook. |
| `course.env` | The settings file of the course day: the endpoint, the models and their list prices. It holds no key and applies only when neither the running process nor `.env` names an endpoint. |
| `.env` | The settings file for work on your own computer: the model endpoint (`LLM_BASE_URL`), the model name (`LLM_MODEL`), the API key (`LLM_API_KEY`) and switches such as `TRAINING_OFFLINE`. It stays on the computer and is never shared or committed; `.env.example` lists every setting with a comment. |
| Offline mode | `TRAINING_OFFLINE=1`, `OFFLINE = True` in the setup cell of a notebook, or no key: LLM calls are answered from the response cache or the offline stub, and texts are embedded by a small local model. No API key is needed. |
| Reference run | The run of every notebook in the offline mode, saved in `notebooks/with_outputs/`. The slides quote its numbers, so a live run of the room can be compared with it. |
| Plan B | Switching a notebook to the offline mode when the model provider cannot be reached, so the afternoon goes on with the reference run. |
| Response cache | Live answers recorded in `data/cache/llm/` and replayed in offline mode. |
| Offline stub | A deterministic stand-in for the language model. Every text answer starts with "[OFFLINE STUB]"; JSON answers carry no marker, so every reply also reports its source as `stub`. |
| Checkpoint | A notebook cell that tests the result of a step and prints "Checkpoint passed" or what to fix. |
| Walkthrough | An afternoon block (W1 to W6) in which the instructor runs a finished notebook step by step and opens the code that produced each result. Participants run the same cells; nobody has to write code. |
| Step | One part of a walkthrough with its own ID, for example W2.3, and a time in minutes. The step IDs are the same in the notebook and in the walkthrough deck. |
| PRIMM | Predict, Run, Investigate, Modify, Make: a method for learning from existing code (Sentance, Waite and Kallia, 2019). Each walkthrough step uses the first four stages; Make is the "Going further" section for the time after the course. |
| Predict cell | A question before a code cell runs: the room says what the cell will show, so the output becomes a test of understanding. |
| Investigate cell | A `show_code(...)` call that prints the function behind a result with its file and line numbers, and a question about one line. |
| Modify cell | An optional cell in which one value can be changed and run again; later steps do not depend on it. |

## Power electronics manufacturing

| Term | Meaning in this course |
|---|---|
| Power module | Power semiconductor chips on an insulating substrate in one package. In an inverter it switches the DC link voltage so that the motor receives an AC voltage. |
| Half-bridge | Two switches in series between the DC link rails. Three half-bridges form a three-phase inverter. |
| SiC MOSFET | A silicon carbide transistor with low switching losses, used in the SH750 and SH1200 modules. |
| IGBT | An insulated-gate bipolar transistor, used in the IH1200 modules. |
| DBC substrate | Direct bonded copper: copper bonded directly to a ceramic, typically aluminium oxide. |
| AMB substrate | Active metal brazed: copper brazed to a ceramic, typically silicon nitride, for better thermal cycling capability. |
| Silver sintering | Joining the chip to the substrate with silver paste under heat and pressure. It replaces solder where joints must withstand higher temperatures. |
| Soldering | Joining parts with a molten solder alloy. |
| Wire bonding | Connecting the top sides of the chips with thin aluminium or copper wires. Ribbon bonding uses flat ribbons. |
| Potting, encapsulation | Filling the module with silicone gel that insulates and protects chips and bonds. |
| End-of-line test | The electrical test of every finished module, for example static parameters and insulation. |
| Junction temperature | The temperature of the semiconductor junction. It must stay below the rated maximum. |
| Thermal resistance | Temperature rise per watt of losses along the heat path, for example from junction to case, Rth(j-c). |
| Power cycling | A reliability test that heats and cools the chips with load current to provoke bond and joint fatigue. |
| Lot | A batch of modules produced together and traced through all process steps, for example L2604-022. |
| Deviation record | A recorded quality event in production or in the field, such as an early test failure or a customer return, with its lot, category, status and the 8D report or failure analysis that treats it. |
| 8D report | A structured problem-solving report in eight disciplines, D1 to D8. |
| Quality ticket | A record in the quality system that starts an investigation. The agent only drafts it, a person decides. |
| MES | Manufacturing execution system: the software that controls and records production on the shop floor, such as orders, lots, process data and test results. |
| QMS | Quality management system: the processes and software that manage controlled documents, deviations, 8D reports and audits. |

## Preferred terms

The decks, the notebooks and the documents of the course use the terms in the left column. An
automatic check of the course material looks for the variants in the right column.

| Use | Avoid |
|---|---|
| retrieval-augmented generation | retrieval augmented generation |
| vector store | vector database |
| reranking, reranker | re-ranking, re-ranker |
| LLM-as-a-judge | LLM-as-judge, LLM as a judge |
| fine-tuning | fine tuning |
| on-premises | on-premise |
| reference answer | ground truth |
| embedding model | embeddings model |
| knowledge cutoff | knowledge cut-off |
