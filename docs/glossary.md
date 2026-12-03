# Glossary

These are the terms of the course, used in the same way in the theory deck, the walkthrough deck,
the notebooks and the documentation. Where a term has common variants, the table "Preferred terms" at
the end shows the form we use and the forms we avoid. The package uses British spelling (behaviour,
optimise, colour); code identifiers keep the names of their libraries.

## Language models

| Term | Meaning in this course |
|---|---|
| Language model, LLM | A neural network that predicts the next token of a text. Large language models (LLMs) have billions of parameters and are trained on very large text collections. |
| Parameters, weights | Two names for the same numbers: the values that training sets in a neural network. A model of 27B has 27 billion of them; stored at 16 bit, each takes two bytes of memory. |
| GPU, graphics processor | A processor with thousands of arithmetic units working in parallel, built for graphics and used for the matrix arithmetic of neural networks. Its memory has to hold the model weights and the KV cache. |
| Transformer | The network architecture of current language models (Vaswani et al., 2017): a stack of blocks of the same design, each with its own weights, also called layers. Each block has self-attention and a feed-forward network that add their results to the residual stream. Llama 3 8B has 32 blocks of 4,096 numbers per token. |
| Decoder-only transformer | A transformer built only from decoder layers with masked self-attention: each token attends only to the tokens before it, and the model is trained to predict the next token. The chat models of the course are of this type. |
| Self-attention | The step of a transformer block in which each token compares its query (what it looks for) with the keys of earlier tokens (what they offer) and adds their values (what they pass on), weighted by the match. The weights come from the scaled dot product of query and key, turned into shares that add up to one by a softmax (Vaswani et al., 2017). In a chat model a token attends only to the tokens before it and to itself. It is the only step in which tokens exchange information. |
| Attention head | One of several attention computations that run side by side in a block, each with its own query matrix, so that different heads can pick up different relations between words. Llama 3 8B has 32 heads in each of its 32 blocks; groups of four heads share one key and one value matrix (grouped-query attention). |
| Feed-forward network, gated feed-forward network (SwiGLU) | The second part of each transformer block: a small network that transforms the vector of every token on its own, without looking at other tokens. In Llama 3 8B it is gated: two parallel layers each widen the 4,096 numbers of a token to 14,336, their results are multiplied element by element, one acting as a gate on the other, and a third layer narrows the product back to 4,096. With self-attention, a block of Llama 3 8B holds about 218 million weights. |
| Residual stream | The vectors of the tokens as they pass from block to block. Self-attention and the feed-forward network each add their result to the stream instead of replacing it. |
| Grouped-query attention, GQA | Attention in which several query heads share one key head and one value head, so that fewer keys and values have to be kept in the KV cache (Ainslie et al., 2023). Llama 3 8B lets 32 query heads share 8 key-value heads, which makes its cache four times smaller. |
| Token | The unit a model reads and writes: a word, part of a word or a punctuation mark. In English, one token is about four to five characters; the offline run counts four characters of the request as one token. |
| Tokeniser | The component that splits text into tokens and maps each token to a number. |
| Context window | The maximum number of tokens a model processes in one request, prompt and answer together. Llama 3.1 8B reads up to 131,072 tokens. |
| Knowledge cutoff | The date after which a model has seen no training data. Company documents are never part of that knowledge. |
| Pre-training | The first training phase: next-token prediction on a very large text collection. |
| Post-training | The later training phases (instruction tuning, preference optimisation) that turn a pre-trained model into an assistant. |
| Fine-tuning | Further training on own examples to change behaviour, format or style. It is not the right tool for facts that change. |
| Long-context prompting | Pasting whole documents into the prompt instead of retrieving passages; it works for a few documents and costs tokens on every question. |
| Reasoning model | A model trained to work through intermediate steps before it answers, so it spends more compute at answer time. |
| Temperature | A sampling setting that divides every score by T before the softmax: 0 gives the most likely tokens and stable answers, higher values give more varied answers. |
| Top-p, nucleus sampling | A sampling setting: the next token is drawn only from the smallest set of most likely tokens whose probabilities add up to at least p (Holtzman et al., 2020). With p = 1 every token can be drawn. |
| Prefill | The first phase of a request: the model processes all prompt tokens in one parallel pass, fills the KV cache and produces the first answer token. It takes longer the longer the prompt is. |
| Decode | The second phase of a request: the model generates the answer one token per pass through the network, each step reading the KV cache. |
| Key-value cache, KV cache | The keys and values that the attention layers computed for earlier tokens, kept in GPU memory so that each decode step computes only the new token. It grows with the length of prompt and answer: in Llama 3 8B and Llama 3.1 8B by 131,072 bytes, about 131 kB, per token, so the full window of Llama 3.1 8B, 131,072 tokens, takes 17.2 GB. |
| Time to first token, TTFT | The time from sending a request until the first token of the answer arrives: waiting in the queue, network and prefill. |
| Tokens per second | The decoding speed that one request sees: answer tokens per second after the first token. |
| Throughput | The tokens (or requests) that a server completes per second over all the requests it serves at the same time. |
| Structured output | An answer in fixed fields that software can read, set by a given JSON schema; step W1.3 of the walkthrough builds on it. |
| System prompt | The instruction at the start of a conversation that sets the rules for every answer. |
| Hallucination | A fluent statement that is not supported by facts or by the given sources. |
| Open-weight model | A language model whose weights are published: anyone may download its weights and run it on their own hardware. |
| Proprietary model | A model that is only available as a service of its provider. |
| Inference server | Software that serves a model through an API, for example vLLM or the llama.cpp server. |
| On-premises | Operated on hardware the company runs itself, as opposed to a cloud service. |
| OpenAI-compatible API | The Chat Completions and embeddings interfaces that most providers and inference servers offer; the course code uses only these. |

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
| Dense vector, sparse vector | A dense vector has a few hundred to a few thousand numbers, nearly all of them other than zero, as an embedding has: 384 or 1,536 in this course. A sparse vector has one entry per word of the vocabulary, almost all of them zero; keyword search such as BM25 works with such vectors. |
| Contrastive training | The usual training of an embedding model: on pairs of texts that belong together, such as a question and the passage that answers it, the model learns to score each text higher with its own partner than with the other texts of the same batch. all-MiniLM-L6-v2 was trained this way on about one billion pairs. |
| Embedding model | The model that computes embeddings. With the API key of the course it is text-embedding-3-small from the OpenAI API, with 1,536 numbers per text; the offline mode uses all-MiniLM-L6-v2, run locally with ONNX Runtime, with 384 numbers per text. |
| Cosine similarity | The similarity of two embeddings: 1 for the same direction, around 0 for unrelated texts. |
| Vector store | The component that keeps embeddings with their chunks and finds the nearest ones for a query. Here it is a small in-process NumPy implementation. |
| Approximate nearest-neighbour search, ANN search | A search that finds most of the nearest vectors without comparing the query with every vector, for example with an HNSW graph; for its speed it may miss a few of the true nearest neighbours. An exact scan of 100,000 vectors takes about 12 ms on one processor core of the build machine of the course, so an index pays off above about 100,000 chunks, not for this corpus. |
| HNSW | Hierarchical navigable small world: a graph index for approximate nearest-neighbour search (Malkov and Yashunin, 2018). Each vector is linked to near neighbours on several layers; a search starts on the sparse top layer and moves greedily towards the query, layer by layer. In the bottom layer it keeps a list of the best candidates; the length of that list, ef, sets the balance between speed and the share of the true nearest neighbours that the search finds. It is widely used for large collections. |
| Dense retrieval, dense search | Search by embedding similarity, that is by meaning, with dense vectors. |
| BM25 | A lexical ranking function that scores exact term matches, weighted by how rare a term is and by document length. |
| Hybrid search | Dense retrieval and BM25 combined, here with reciprocal rank fusion. |
| Reciprocal rank fusion, RRF | Merging ranked lists by adding 1 / (k + rank) for each document, so that the scores of different methods need not be comparable. |
| Reranker | A model that reads the question and one candidate passage together and scores their relevance, usually a cross-encoder. |
| Reranking | Reordering the retrieved candidates with a reranker before the top passages go to the model. |
| Cross-encoder | A model that encodes question and passage together. It ranks more accurately than embeddings but is too slow to search a whole corpus. |
| Stand-in reranker, lexical fallback reranker | The reranker the package uses when the cross-encoder is not downloaded. It scores term overlap and names itself in every output. |
| Query transformation | Rewriting a question before retrieval, for example by splitting it, expanding abbreviations or writing a hypothetical answer (HyDE). |
| Prompt assembly | Putting instructions, retrieved context and question into the prompt in a fixed order. |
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
| MRR | Mean reciprocal rank: 1 when the right document ranks first, 0.5 when second, averaged over the test questions; in general the average of 1 / rank of the first relevant document. |
| nDCG@k | Normalised discounted cumulative gain: rewards relevant documents near the top of the ranking. |
| Revision check, another revision ranked above the right one, superseded first | A metric added in this package, `superseded_first` in the code and the notebooks: the number of questions in which another revision of a relevant document ranks above every relevant one (baseline 4 of 40, improved pipeline 0, improved pipeline without filters 10). Recall cannot see this error. With metadata filters the zero is built in, because the filter removes old revisions before ranking unless the question names one; what has to be checked is that the filters drop no relevant source (recall@5 0.975 with and without them). |
| Faithfulness | Whether every claim of an answer is supported by the retrieved context; measured as the share of the answer's claims that the context supports (Es et al., 2023). |
| Answer relevance | Whether the answer addresses the question that was asked; Ragas measures it as the similarity between the question and questions generated back from the answer. |
| Context precision | Whether the relevant passages are ranked above the irrelevant ones in the retrieved list; the mean of precision@k over the positions of the relevant passages (Ragas documentation). |
| Context recall | The share of the claims of the reference answer that the retrieved passages support (Ragas documentation). |
| Correctness | Whether the answer agrees with the reference answer. |
| Citation accuracy | Share of the cited documents that are relevant to the question. |
| LLM-as-a-judge | A language model that grades answers against a rubric. It must be validated against reference grades before its grades are trusted; judge models tend to favour the first of two answers, longer answers and answers of their own model (Zheng et al., 2023). |
| Word-overlap judge | The judge of the reference run: a rule that grades an answer as faithful when its words overlap with the retrieved passages, standing in for a language model. It calls correct paraphrases, calculated values and refusals unfaithful (step W4.5). |
| Cohen's kappa | Agreement between two raters corrected for chance, (p_o − p_e) / (1 − p_e), where p_o is the observed agreement and p_e the agreement expected by chance: 1 is perfect agreement, 0 is chance level (Cohen, 1960). With a dozen graded answers its 95 % interval is wide. |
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
| Agentic RAG | RAG in which the model decides in a loop whether to search, with which query, whether to search again and which other tools to call, instead of one fixed search before one model call. It costs more model calls and time. |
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
| NIS 2 | Directive (EU) 2022/2555, the NIS 2 Directive on cybersecurity. Manufacturers of electronic and electrical products can be in scope and then need security measures and incident reporting. |

## Course infrastructure

| Term | Meaning in this course |
|---|---|
| Google Colab | The browser service of Google in which the afternoon runs. Each notebook gets a runtime, a rented computer in a Google data centre that starts empty: the setup cells copy the course code onto it and install the packages. |
| Colab secret | A value stored in the Colab account and handed to a notebook only on request. The key of the course lives in the secret `LLM_API_KEY`, so it never appears in a notebook. |
| `course.env` | The settings file of the course day: the endpoint, the models and their list prices. It holds no key and applies only when neither the running process nor `.env` names an endpoint. |
| `.env` | The settings file for work on your own computer: the model endpoint (`LLM_BASE_URL`), the model name (`LLM_MODEL`), the API key (`LLM_API_KEY`) and switches such as `TRAINING_OFFLINE`. It stays on the computer and is never shared or committed; `.env.example` lists every setting with a comment. |
| Offline mode | `TRAINING_OFFLINE=1`, `OFFLINE = True` in the setup cell of a notebook, or no key: LLM calls are answered from the response cache or the offline stub, and texts are embedded by a small local model. No API key is needed. |
| Reference run | The run of every notebook in the offline mode, saved in `notebooks/with_outputs/`. It is the source of the quality numbers on the slides, so a live run of the room can be compared with it; times come from the measurement scripts named in each footnote. |
| Plan B | Switching a notebook to the offline mode when the model provider cannot be reached, so the afternoon goes on with the reference run. |
| Response cache | Live answers recorded in `data/cache/llm/` and replayed in offline mode. |
| Offline stub, stand-in model | A deterministic stand-in for the language model. Every text answer starts with "[OFFLINE STUB]"; JSON answers carry no marker, so every reply also reports its source as `stub`. |
| Checkpoint | A notebook cell that tests the result of a step and prints "Checkpoint passed" or what to fix. |
| Walkthrough | An afternoon block (W1 to W6) in which the instructor runs a finished notebook step by step and opens the code that produced each result. Participants run the same cells; nobody has to write code. |
| Step | One part of a walkthrough with its own ID, for example W2.3, and a time in minutes. The step IDs are the same in the notebook and in the walkthrough deck. |
| PRIMM | Predict, Run, Investigate, Modify, Make: a method for learning from existing code (Sentance, Waite and Kallia, 2019). Walkthrough steps use the first three stages as moves 1 to 3 and end with a checkpoint where a result can be checked; some offer Modify as an optional fifth move. Make is the "Going further" section for the time after the course. |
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
