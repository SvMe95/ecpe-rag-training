# Glossary

These are the terms of the course, used in the same way in the
notebooks, the code and the documentation. Where a term has common variants, the table "Preferred terms" at
the end shows the form we use and the forms we avoid. The package uses British spelling (behaviour,
optimise, colour), and code identifiers keep the names of their libraries.

## Language models

| Term | Meaning in this course |
|---|---|
| Language model, LLM | A neural network that predicts the next token of a text. Large language models (LLMs) have billions of parameters and are trained on very large text collections. |
| Parameters, weights | Two names for the same numbers: the values that training sets in a neural network. A model of 27B has 27 billion of them. Stored at 16 bit, each takes two bytes of memory. |
| GPU, graphics processor | A processor with thousands of arithmetic units working in parallel, built for graphics and used for the matrix arithmetic of neural networks. Its memory has to hold the model weights and the KV cache. |
| Transformer | The network architecture of current language models (Vaswani et al., 2017): a stack of blocks of the same design, each with its own weights, also called layers. Each block has self-attention and a feed-forward network that add their results to the residual stream. Llama 3 8B has 32 blocks of 4,096 numbers per token. |
| Decoder-only transformer | A transformer built only from decoder layers with masked self-attention: each token attends only to the tokens before it, and the model is trained to predict the next token. The chat models of the course are of this type. |
| Self-attention | The step of a transformer block in which each token compares its query (what it looks for) with the keys of earlier tokens (what they offer) and adds their values (what they pass on), weighted by the match. The weights come from the scaled dot product of query and key, turned into shares that add up to one by a softmax (Vaswani et al., 2017). In a chat model a token attends only to the tokens before it and to itself. It is the only step in which tokens exchange information. |
| Attention head | One of several attention computations that run side by side in a block, each with its own query matrix, so that different heads can pick up different relations between words. Llama 3 8B has 32 heads in each of its 32 blocks, and groups of four heads share one key and one value matrix (grouped-query attention). |
| Feed-forward network, gated feed-forward network (SwiGLU) | The second part of each transformer block: a small network that transforms the vector of every token on its own, without looking at other tokens. In Llama 3 8B it is gated: two parallel layers each widen the 4,096 numbers of a token to 14,336, their results are multiplied element by element, one acting as a gate on the other, and a third layer narrows the product back to 4,096. With self-attention, a block of Llama 3 8B holds about 218 million weights. |
| Residual stream | The vectors of the tokens as they pass from block to block. Self-attention and the feed-forward network each add their result to the stream instead of replacing it. |
| Grouped-query attention, GQA | Attention in which several query heads share one key head and one value head, so that fewer keys and values have to be kept in the KV cache (Ainslie et al., 2023). Llama 3 8B lets 32 query heads share 8 key-value heads, which makes its cache four times smaller. |
| Token | The unit a model reads and writes: a word, part of a word or a punctuation mark. In English, one token is about four to five characters. The estimate of step W0.4 counts four characters as one token. |
| Tokeniser | The component that splits text into tokens and maps each token to a number. |
| Context window | The maximum number of tokens a model processes in one request, prompt and answer together. Llama 3.1 8B reads up to 131,072 tokens. |
| Knowledge cutoff | The date after which a model has seen no training data. Company documents are never part of that knowledge. |
| Pre-training | The first training phase: next-token prediction on a very large text collection. |
| Post-training | The later training phases (instruction tuning, preference optimisation) that turn a pre-trained model into an assistant. |
| Fine-tuning | Further training on own examples to change behaviour, format or style. It is not the right tool for facts that change. |
| Long-context prompting | Pasting whole documents into the prompt instead of retrieving passages. It works for a few documents and costs tokens on every question. |
| Reasoning model | A model trained to work through intermediate steps before it answers, so it spends more compute at answer time. |
| Temperature | A sampling setting that divides every score by T before the softmax: 0 gives the most likely tokens and stable answers, higher values give more varied answers. |
| Top-p, nucleus sampling | A sampling setting: the next token is drawn only from the smallest set of most likely tokens whose probabilities add up to at least p (Holtzman et al., 2020). With p = 1 every token can be drawn. |
| Prefill | The first phase of a request: the model processes all prompt tokens in one parallel pass, fills the KV cache and produces the first answer token. It takes longer the longer the prompt is. |
| Decode | The second phase of a request: the model generates the answer one token per pass through the network, each step reading the KV cache. |
| Key-value cache, KV cache | The keys and values that the attention layers computed for earlier tokens, kept in GPU memory so that each decode step computes only the new token. It grows with the length of prompt and answer: in Llama 3 8B and Llama 3.1 8B by 131,072 bytes, about 131 kB, per token, so the full window of Llama 3.1 8B, 131,072 tokens, takes 17.2 GB. |
| Time to first token, TTFT | The time from sending a request until the first token of the answer arrives: waiting in the queue, network and prefill. |
| Tokens per second | The decoding speed that one request sees: answer tokens per second after the first token. |
| Throughput | The tokens (or requests) that a server completes per second over all the requests it serves at the same time. |
| Structured output | An answer in fixed fields that software can read, set by a given JSON schema. Step W1.3 builds on it. |
| System prompt | The instruction at the start of a conversation that sets the rules for every answer. |
| Hallucination | A fluent statement that is not supported by facts or by the given sources. |
| Open-weight model | A language model whose weights are published: anyone may download its weights and run it on their own hardware. |
| Proprietary model | A model that is only available as a service of its provider. |
| Inference server | Software that serves a model through an API, for example vLLM or the llama.cpp server. |
| On-premises | Operated on hardware the company runs itself, as opposed to a cloud service. |
| OpenAI-compatible API | The Chat Completions and embeddings interfaces that most providers and inference servers offer. The course code uses only these. |

## Retrieval-augmented generation

| Term | Meaning in this course |
|---|---|
| Retrieval-augmented generation, RAG | Answering a question from documents that are retrieved at answer time and passed to the model as context. |
| Indexing pipeline | Parse, chunk, embed, store: the steps that prepare the documents for search. It runs when documents change. |
| Query pipeline | Retrieve, rerank, assemble the prompt and generate. It runs for every question. |
| Parsing | Turning a PDF, DOCX or Markdown file into text. Table-aware parsing keeps each table row with its column headers. |
| Chunk | A passage of a document that is indexed and retrieved as one unit. |
| Chunking | Splitting documents into chunks: fixed-size (by character count), recursive (at paragraph and sentence boundaries) or structure-aware (at headings and table borders). |
| Context header, chunk header | A short line in front of each chunk with document ID, title, document type, product and revision, so that retrieval and the model know where the chunk comes from. |
| Metadata | Fields stored with each chunk, such as product, document type, revision and status. |
| Metadata filter | A condition on metadata, for example "product SH1200 and status current", applied before ranking. |
| Revision | A version of a controlled document. The current revision replaces all superseded ones. |
| Embedding | A vector of numbers that represents the meaning of a text. |
| Dense vector, sparse vector | A dense vector has a few hundred to a few thousand numbers, nearly all of them other than zero, as an embedding has: 1,536 in this course. A sparse vector has one entry per word of the vocabulary, almost all of them zero. Keyword search such as BM25 works with such vectors. |
| Contrastive training | The usual training of an embedding model: on pairs of texts that belong together, such as a question and the passage that answers it, the model learns to score each text higher with its own partner than with the other texts of the same batch. all-MiniLM-L6-v2 was trained this way on about one billion pairs. |
| Embedding model | The model that computes embeddings. In this course it is text-embedding-3-small from the OpenAI API, with 1,536 numbers per text. |
| Cosine similarity | The similarity of two embeddings: 1 for the same direction, around 0 for unrelated texts. |
| Vector store | The component that keeps embeddings with their chunks and finds the nearest ones for a query. Here it is LangChain's `InMemoryVectorStore`, which keeps the vectors in memory and compares a query with every one of them. |
| Approximate nearest-neighbour search, ANN search | A search that finds most of the nearest vectors without comparing the query with every vector, for example with an HNSW graph. In exchange for its speed it may miss a few of the true nearest neighbours. An exact scan of 100,000 vectors takes about 12 ms on one processor core of the build machine of the course, so an index pays off only above about 100,000 chunks, far more than this corpus holds. |
| HNSW | Hierarchical navigable small world: a graph index for approximate nearest-neighbour search (Malkov and Yashunin, 2018). Each vector is linked to near neighbours on several layers. A search starts on the sparse top layer and moves greedily towards the query, layer by layer. In the bottom layer it keeps a list of the best candidates, and the length of that list, ef, sets the balance between speed and the share of the true nearest neighbours that the search finds. It is widely used for large collections. |
| Dense retrieval, dense search | Search by embedding similarity, that is by meaning, with dense vectors. |
| BM25 | A lexical ranking function that scores exact term matches, weighted by how rare a term is and by document length. |
| Hybrid search | Dense retrieval and BM25 combined, here with reciprocal rank fusion in LangChain's `EnsembleRetriever`. |
| Reciprocal rank fusion, RRF | Merging ranked lists by adding 1 / (k + rank) for each document, so that the scores of different methods need not be comparable. |
| Reranker | A model that reads the question and one candidate passage together and scores their relevance, usually a cross-encoder. |
| Reranking | Reordering the retrieved candidates with a reranker before the top passages go to the model. |
| Cross-encoder | A model that encodes question and passage together. It ranks more accurately than embeddings but is too slow to search a whole corpus. |
| Lexical reranker, word comparison | The reranker of the improved pipeline. It scores the identifiers and words that question and passage share, needs no model and prints its name in every output. |
| LLM reranker, listwise reranking | A language model that receives the question and all candidates in one request and returns them in the order of their relevance, here LangChain's `LLMListwiseRerank` with the course model (step W3.5). |
| Query transformation | Rewriting a question before retrieval, for example by splitting it, expanding abbreviations or writing a hypothetical answer (HyDE). |
| Query rewriting, multi-query retrieval | The model writes several search queries for one question, each query is searched, and the chunks found are joined into one set, here with LangChain's `MultiQueryRetriever` (step W3.8). |
| Prompt assembly | Putting instructions, retrieved context and question into the prompt in a fixed order. |
| Prompt template | A prompt with placeholders that are filled for every question, here LangChain's `ChatPromptTemplate` `ANSWER_PROMPT` with the placeholders `context` and `question`. |
| Grounded answer | An answer that states only what the retrieved context supports. |
| Citation | A reference in the answer to the document ID and revision that support a statement. |
| Abstention, refusal | Answering "the documents do not contain this information" instead of guessing. |

## Evaluation

| Term | Meaning in this course |
|---|---|
| Test set | Questions with reference answers, question types and the IDs of their source documents. Here `data/eval/testset.csv` with 46 items. |
| Reference answer | The answer an expert accepts as correct for a test question. |
| Question type | The category of a test question: factual_table, multi_doc, procedural, revision_sensitive, unanswerable or variant_disambiguation. |
| Unanswerable question | A test question whose answer is not in the corpus. The correct response is abstention. |
| Baseline, improved pipeline | The two pipelines compared in module T4 and step W4.2. Baseline: plain text, 800-character chunks without overlap (103 chunks), dense search only, plainer than the first pipeline of W2. Improved pipeline: table-aware parser, chunks along headings with a context header, metadata filters, hybrid search and a reranker. |
| Hit rate@k | Share of questions for which at least one relevant document is among the top k results. |
| Recall@k | Share of the relevant documents of a question that appear among the top k results, averaged over all questions. |
| MRR | Mean reciprocal rank, the average of 1 / rank of the first relevant document over the test questions. A question scores 1 when the right document ranks first and 0.5 when it ranks second. |
| nDCG@k | Normalised discounted cumulative gain: rewards relevant documents near the top of the ranking. |
| Revision check, another revision ranked above the right one, superseded first | A metric added in this package, `superseded_first` in the code and the notebooks: the number of questions in which another revision of a relevant document ranks above every relevant one (baseline 7 of 40, improved pipeline 0, improved pipeline without filters 2, in the reference run of decision 193). Recall cannot see this error. With metadata filters the zero is built in, because the filter removes old revisions before ranking unless the question names one. What has to be checked is that the filters drop no relevant source (recall@5 0.988 with them and 0.975 without). |
| Faithfulness | Whether every claim of an answer is supported by the retrieved context, measured as the share of the answer's claims that the context supports (Es et al., 2023). |
| Answer relevance | Whether the answer addresses the question that was asked. Ragas measures it as the similarity between the question and questions generated back from the answer. |
| Context precision | Whether the relevant passages are ranked above the irrelevant ones in the retrieved list, measured as the mean of precision@k over the positions of the relevant passages (Ragas documentation). |
| Context recall | The share of the claims of the reference answer that the retrieved passages support (Ragas documentation). |
| Correctness | Whether the answer agrees with the reference answer. |
| Citation accuracy | Share of the cited documents that are relevant to the question. |
| LLM-as-a-judge | A language model that grades answers against a rubric. It must be validated against reference grades before its grades are trusted. Judge models tend to favour the first of two answers, longer answers and answers of their own model (Zheng et al., 2023). |
| Word-overlap judge | The judge of the reference run: a rule that grades an answer as faithful when its words overlap with the retrieved passages, standing in for a language model. It calls correct paraphrases, calculated values and refusals unfaithful (step W4.5). |
| Cohen's kappa | Agreement between two raters corrected for chance, (p_o − p_e) / (1 − p_e), where p_o is the observed agreement and p_e the agreement expected by chance: 1 is perfect agreement, 0 is chance level (Cohen, 1960). With a dozen graded answers its 95 % interval is wide. |
| Offline evaluation | Evaluation on a fixed test set before a release. |
| Online evaluation | Monitoring the quality of real use, for example with user feedback and sampled expert reviews. |
| Regression test | A test that reruns the test set after each change and fails when quality drops. |
| Tracing | Recording every step of a request (retrieval, prompts, tool calls, tokens, latency) so that failures can be explained. |

## Agents

| Term | Meaning in this course |
|---|---|
| Tool calling | The model requests a function call with JSON arguments, and the application decides whether to run it and returns the result. |
| Tool | A function with a name, a description and a JSON schema that the model may request. |
| Agent | A system in which the model decides which tools to call, and in which order, until it can answer. |
| Agentic RAG | RAG in which the model decides in a loop whether to search, with which query, whether to search again and which other tools to call, instead of one fixed search before one model call. It costs more model calls and time. |
| Agent loop | The repeated cycle of plan, act (tool call) and observe (tool result). |
| Workflow | A fixed sequence of steps defined in code. It is the better choice where the process is known. |
| Allowlist | The list of tools an agent may use. Requests for any other tool are refused. |
| Human confirmation | A step in which a person approves or declines an action before it runs, here the quality ticket draft. |
| Step limit | The maximum number of model calls in one run before the agent must stop, here six (`ModelCallLimitMiddleware`). |
| Output check | A check in code of the agent's final answer: an answer that cites no document or lot ID and is not the refusal sentence is flagged with a warning note. |
| Trace | The record of one agent run: one row per model call, tool call and check, with inputs, output, status, duration and tokens. |
| Indirect prompt injection | Instructions hidden in a document or tool result that try to make the model act against its rules. |
| Model Context Protocol, MCP | An open protocol that standardises how assistants connect to tools and data sources. |
| Multi-agent system | Several agents with separate roles that pass work to each other. |

## LangChain

| Term | Meaning in this course |
|---|---|
| LangChain | An open-source Python framework with common interfaces for chat models, documents, text splitters, vector stores, retrievers, tools and agents of many providers. The course uses the maintained packages `langchain`, `langchain-core`, `langchain-openai`, `langchain-text-splitters` and `langchain-classic`, and not `langchain-community`. |
| LangGraph | The library under the agents of LangChain. It runs an agent as a graph of steps, keeps its state and can pause it until a person decides. |
| Document | The LangChain object for a text with its metadata, the text in `page_content` and the fields in `metadata`. The course uses it for whole documents and for chunks. |
| Document loader | A class that reads files and returns `Document` objects. `CorpusLoader` reads the corpus of the course. |
| Text splitter | A component that cuts documents into chunks by a strategy, for example `RecursiveCharacterTextSplitter`. |
| Retriever | A component that returns a ranked list of documents for a question, for example the retriever of the vector store, `BM25Retriever` or `EnsembleRetriever`. |
| Chain, Kette | Components joined with the operator `\|`, each receiving the output of the one before, for example prompt, model and output parser. The German notebook texts call it Kette. |
| Runnable | The common interface of models, prompts, retrievers and chains in LangChain: `invoke` for one input, `batch` for several at once. |
| Callback | An object that LangChain calls at the start and at the end of every model call and tool call. `UsageCounter` counts the tokens for the cost estimate, `Tracer` writes the trace. |
| Middleware | Code that LangChain runs at fixed points of the agent loop, before or after a model call or around a tool call. The guard rails of the course are middleware: step limit, human confirmation, injection screen and output check. |
| Checkpointer | A store that keeps the state of an agent run, so that the run can pause for a person and continue afterwards. The course uses `InMemorySaver`. |
| Graph | The nodes and edges of a chain or an agent, returned by `get_graph()`. `plot_graph` draws it with the way of one run. |

## Governance

This section gives an overview for orientation and is no legal advice. Theory module T6 lists
the legal texts and their dates.

| Term | Meaning in this course |
|---|---|
| AI Act | Regulation (EU) 2024/1689, the EU law on AI systems. Its duties apply in stages from February 2025 to August 2028. Most document assistants are not high-risk. |
| High-risk AI system | An AI system covered by Annex I or Annex III of the AI Act. It must meet strict duties, among them risk management, data quality, logging and human oversight. |
| Annex I (AI Act) | The list of EU product laws, such as those for machinery. AI that is a safety component of such a product, or the product itself, is high-risk when the product needs a third-party conformity assessment. These duties apply from 2 August 2028. |
| Annex III (AI Act) | The list of stand-alone uses that are high-risk, such as recruitment, education or the operation of critical infrastructure. These duties apply from 2 December 2027. |
| Digital Omnibus on AI | Regulation (EU) 2026/1744, which moved the high-risk dates of the AI Act to December 2027 and August 2028. |
| GDPR | Regulation (EU) 2016/679 on personal data. Names in logs and stored questions are personal data. |
| Works council | The elected staff representation of a German company. Under § 87 BetrVG it must consent to technical systems that can monitor employees, such as a log of their questions. |
| Data Act | Regulation (EU) 2023/2854 on access to the data of connected products, such as machines. It applies from September 2025. |
| NIS 2 | Directive (EU) 2022/2555, the NIS 2 Directive on cybersecurity. Manufacturers of electronic and electrical products can be in scope and then need security measures and incident reporting. |

## Course infrastructure

| Term | Meaning in this course |
|---|---|
| Google Colab | The browser service of Google in which the notebooks run. Each notebook gets a runtime, a machine in a Google data centre that starts empty. The setup cells copy the course code onto it and install the packages. |
| Colab secret | A value stored in the Colab account and handed to a notebook only on request. The key of the course is stored in the secret `LLM_API_KEY`, so it never appears in a notebook. |
| `course.env` | The settings file of the course day: the endpoint, the models and their list prices. It holds no key and applies only when neither the running process nor `.env` sets an endpoint. |
| `.env` | The settings file for work on your own computer: the model endpoint (`LLM_BASE_URL`), the model name (`LLM_MODEL`), the API key (`LLM_API_KEY`) and the embedding model (`EMBEDDING_MODEL`). It stays on the computer and is never shared or committed. `.env.example` lists every setting with a comment. |
| Reference run | The run of every notebook with the models of the course, saved with the notebooks in `notebooks/`. It is the source of the numbers marked *Referenzlauf* in the notebooks and of `qa/eval_results.csv`, so a run of your own can be compared with it. Values that depend on the language model differ from run to run. |
| Mock endpoint, stand-in model | A local server in `tests/mock_endpoint.py` that imitates the model API for the unit tests. A rule-based stand-in writes its answers, so the tests need neither network nor key. |
| Walkthrough | A block of the course (W1 to W5) in which the instructor runs a finished notebook step by step and opens the code that produced each result. Participants run the same cells and write no code. |
| Step | One part of a walkthrough with its own ID, for example W2.3, and a time in minutes. The step IDs are the same in the notebook and on the summary slides of the theory deck. |
| Theory quote | The quote under the heading of a walkthrough step: one or two slide titles of the theory deck, word for word, with their module (T1 to T6). The step shows this idea in code. |
| `show_code` | A helper that prints a function of `src/pe_rag/` with its file and line numbers. `docs/code_tour.md` lists the function behind each step. |
| Variation cell | An optional cell that changes one value and runs again. It uses variables of its own, so later steps do not depend on it. |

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
