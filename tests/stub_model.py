"""Rule-based stand-in for a language model, the answers of ``mock_endpoint.py``.

The stand-in follows fixed rules: it extracts sentences from the retrieved context,
calls tools in a fixed order and fills structured outputs with regular expressions.
Its only purpose is that the tests and a rehearsal of the notebooks run without network
access and without a key. Every answer of the stand-in starts with ``[STUB]`` so that
nobody mistakes it for the output of a language model. A model gives other answers.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

LABEL = "[STUB]"
_STOPWORDS = set(
    [
        "a",
        "an",
        "the",
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "by",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "what",
        "which",
        "who",
        "how",
        "why",
        "when",
        "does",
        "do",
        "did",
        "with",
        "from",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "than",
        "our",
        "we",
        "you",
        "your",
        "can",
        "could",
        "should",
        "would",
        "will",
        "per",
        "into",
        "about",
        "there",
        "their",
        "any",
        "all",
        "give",
        "list",
        "name",
        "tell",
        "me",
        "please",
    ]
)
_DOC_HEADER = re.compile(r"^\[([A-Z0-9]+-\d{3}-[A-Z])\]", re.MULTILINE)
# After "Context:", a block starts the context or follows a blank line. Its ID may be a
# file name.
_BLOCK_START = re.compile(r"(?:^Context:\n|\n\n)\[(\w[\w.\-]*)\] ", re.MULTILINE)
_LOT = re.compile(r"\bL\d{4}-\d{3}\b")
_COUNTER: dict[str, int] = {}


# The first tokens the mock endpoint returns with their log probabilities when a request
# asks for logprobs (step W1.2), shaped like an answer of the course model.
FIRST_TOKENS = [("Sil", -0.46), ("L", -1.99), ("Lot", -2.22), ("Kup", -2.27), ("S", -4.6)]


def count_tokens(content: Any) -> int:
    """Estimate a token count (about four characters per token in English)."""
    return max(1, len(json.dumps(content, ensure_ascii=False)) // 4)


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _question_of(text: str) -> str:
    match = re.search(r"Question:\s*(.+)", text)
    return match.group(1).strip() if match else text.strip()


def _continues(previous: str, line: str) -> bool:
    """Tell whether a line goes on with the sentence of the line before it.

    PDF text breaks long sentences over several lines. A line that starts in
    lowercase after a line of prose is such a continuation. Table rows and
    headings never continue.
    """
    return line.strip()[:1].islower() and not previous.lstrip().startswith(("|", "#"))


def _block_headers(text: str) -> list[re.Match[str]]:
    """Find the lines that start a context block: ``[DOC-ID]`` at the start of a line.

    Course document IDs are recognised by their form. The ID of a document of
    your own is its file name, so it is recognised by its place in a prompt of
    ``build_messages``: after the line "Context:" or after a blank line. Every
    further line that starts with one of these IDs, such as the context header
    of a chunk, counts as a header too.
    """
    ids = set(_DOC_HEADER.findall(text))
    if "Context:\n" in text:
        ids |= set(_BLOCK_START.findall(text))
    if not ids:
        return []
    names = "|".join(re.escape(doc_id) for doc_id in sorted(ids, key=len, reverse=True))
    return list(re.finditer(rf"^\[({names})\]", text, re.MULTILINE))


def _context_sentences(text: str) -> list[tuple[int, str, list[str]]]:
    """Split a context of ``[DOC-ID]`` blocks into (block rank, doc_id, sentence lines).

    The rank counts the blocks from 0, in the order of the context, which is the
    retrieval order: block 0 holds the best hit. The first line of a block, with
    the title and revision, and Markdown headings are skipped: they name a
    document but do not answer a question. A sentence that the PDF broke over
    several lines comes back as the list of its pieces, one per line.
    """
    sentences: list[tuple[int, str, list[str]]] = []
    matches = _block_headers(text)
    for rank, match in enumerate(matches):
        end = matches[rank + 1].start() if rank + 1 < len(matches) else len(text)
        block = text[match.end() : end].split("Question:")[0]
        _title, _, body = block.partition("\n")
        paragraphs: list[str] = []
        previous = ""
        for line in body.splitlines():
            if line.lstrip().startswith("#"):
                previous = line
                continue
            if paragraphs and _continues(previous, line):
                paragraphs[-1] += "\n" + line.strip()
            else:
                paragraphs.append(line)
            previous = line
        for paragraph in paragraphs:
            for sentence in re.split(r"(?<=[.;])\s+", paragraph):
                pieces = [piece.strip(" |-") for piece in sentence.split("\n")]
                sentences.append((rank, match.group(1), pieces))
    return sentences


# A number followed by a unit, such as "20 MPa", "180 s", "8 %" or "0.12 K/W".
_VALUE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(?:%|°C|K/W|K|MPa|kPa|bar|kV|V|mA|A|kW|W|mm|µm|um|nm|ms|µs|us|ns|"
    r"min|h|s|kHz|MHz|Hz|N|mΩ|Ω|pC|nC|mJ|J|g|kg|ppm|cycles)(?![\w/])"
)


def _line_score(question_terms: set[str], line: str, rank: int) -> float:
    """Score one line of a sentence. 0 if it shares less than a third of the terms."""
    if len(line) <= 12:
        return 0.0
    overlap = len(question_terms & _terms(line)) / max(1, len(question_terms))
    if overlap < 0.34:
        return 0.0
    value_bonus = 0.2 if _VALUE.search(line) else 0.0
    return (overlap + value_bonus) / (1 + 0.15 * rank)


def extractive_answer(question: str, context: str) -> str:
    """Answer by copying the two context sentences that best match the question.

    A line qualifies if it shares at least a third of the question's terms.
    Like a reader who starts with the best passage, the stand-in prefers lines
    from higher-ranked blocks and lines that state a value with a unit: the
    score is the term overlap, plus 0.2 for a value, divided by 1 + 0.15 per
    block of rank. A sentence scores as its best line, so a long sentence does
    not win by its length alone, and the answer quotes the whole sentence. A
    sentence that adds no new term to what is already quoted from the same
    document is skipped.

    Args:
        question: The user question.
        context: Retrieved text blocks, each starting with ``[DOC-ID]``, best first.

    Returns:
        An answer with citations, or the fixed abstention sentence.
    """
    q_terms = _terms(question)
    scored = []
    for rank, doc_id, lines in _context_sentences(context):
        score = max(_line_score(q_terms, line, rank) for line in lines)
        if score > 0:
            sentence = " ".join(line for line in lines if line)
            if sentence.endswith(";"):
                sentence = sentence[:-1] + "."
            scored.append((score, doc_id, sentence))
    # A stable sort keeps the context order among equal scores.
    scored.sort(key=lambda item: -item[0])
    best: list[tuple[str, str]] = []
    quoted: dict[str, set[str]] = {}  # terms already quoted from each document
    for _, doc_id, sentence in scored:
        terms = _terms(sentence)
        if terms <= quoted.get(doc_id, set()):
            continue  # a repeat, for example from overlapping chunks, adds nothing
        best.append((doc_id, sentence))
        quoted.setdefault(doc_id, set()).update(terms)
        if len(best) == 2:
            break
    if not best:
        return f"{LABEL} The provided documents do not contain this information."
    parts = [f"{sentence} [{doc_id}]" for doc_id, sentence in best]
    return f"{LABEL} Extractive answer from the context: " + " ".join(parts)


_TEXTBOOK = {
    "half-bridge": (
        "A half-bridge module contains two power switches in series, a high side "
        "and a low side, which together form one phase leg of an inverter."
    ),
    "sinter": (
        "Silver sintering joins the die to the substrate with a silver layer "
        "formed under heat and pressure. It melts far above solder."
    ),
    "wire bond": (
        "Wire bonds connect the top side of the die to the substrate. Heavy "
        "aluminium wire is bonded ultrasonically."
    ),
    "power cycling": (
        "Power cycling heats the chips with their own load current and stresses "
        "bond wires and solder layers through repeated temperature swings."
    ),
    "power module": (
        "A power module switches the DC link voltage of an inverter on and off at high "
        "frequency, so that the motor receives an AC voltage. It also conducts the losses "
        "of the chips to the cooler."
    ),
    "voids": "Insufficient solder paste volume.",
}
_PARAPHRASES = [
    "In short: {core}",
    "Put simply, {core}",
    "One way to describe it: {core}",
]


def _closed_book(question: str, temperature: float) -> str:
    low = question.lower()
    product = re.search(r"\b(SH750|SH1200|IH1200)\b", question)
    if product:
        # Simulated hallucination: fluent, confident and wrong. The products are
        # fictional, so a plain model has never seen their documents.
        claims = []
        if "resistance" in low:
            claims.append("a typical on-resistance of 1.9 mΩ")
        elif "short-circuit" in low or "short circuit" in low:
            claims.append("a short-circuit withstand time of 10 µs")
        elif "junction" in low or "temperature" in low:
            claims.append("a maximum junction temperature of 150 °C")
        if "die attach" in low or "die-attach" in low or "attach" in low:
            claims.append("a lead-free solder die attach")
        if not claims:
            claims.append("an operating range that matches industry standard modules")
        value = _VALUE.search(claims[0])
        if value and re.search(r"\bnumber\b.*\bonly\b", low):
            # Pressed for a number, the stand-in gives the bare value, as a model would.
            return f"{LABEL} Simulated closed-book answer: {value.group(0)}"
        return (
            f"{LABEL} Simulated closed-book answer: the {product.group(1)} module is specified "
            f"with {' and '.join(claims)}."
        )
    core = next(
        (text for key, text in _TEXTBOOK.items() if key in low),
        "no recording exists for this prompt. A live model would answer here.",
    )
    if temperature <= 0.2:
        return f"{LABEL} {core}"
    key = f"{low}|{temperature}"
    _COUNTER[key] = _COUNTER.get(key, -1) + 1
    template = _PARAPHRASES[_COUNTER[key] % len(_PARAPHRASES)]
    return f"{LABEL} " + template.format(core=core[0].lower() + core[1:])


_ABBREVIATIONS = (
    ("Tj", "junction temperature"),
    ("Rth", "thermal resistance"),
    ("EOL", "end-of-line test"),
    ("PD", "partial discharge"),
)
# Words that a search query can do without, besides the stop words of the stand-in.
_FILLERS = _STOPWORDS | {"so", "many", "much", "often", "really", "still"}


def _query_variants(question: str) -> list[str]:
    """Rewrite a question into three search queries by fixed rules.

    The first query is the question with its abbreviations spelled out. The second
    keeps its key terms only. The third is the question from its first key term on,
    with "lot" before a lot number and "cause of" in front when the question asks why.
    A live model writes freer paraphrases than these three.
    """
    spelled_out = question.strip()
    for short, long in _ABBREVIATIONS:
        spelled_out = re.sub(rf"\b{short}\b", long, spelled_out)
    words = spelled_out.rstrip("?!. ").split()
    keys = [i for i, word in enumerate(words) if word.lower() not in _FILLERS]
    if not keys:
        return [spelled_out] * 3
    key_terms = " ".join(words[i] for i in keys)
    phrase = " ".join(words[keys[0] :])
    phrase = re.sub(rf"(?<!lot )({_LOT.pattern})", r"lot \1", phrase)
    if question.lower().startswith("why"):
        phrase = "cause of " + phrase
    return [spelled_out, key_terms, phrase]


_PROCESS_WORDS = (
    ("sinter", "silver sintering"),
    ("bond", "wire bonding"),
    ("solder", "soldering"),
    ("gel", "encapsulation"),
    ("test", "end-of-line test"),
)


def _fill_field(key: str, spec: dict[str, Any], text: str) -> Any:
    """Fill a schema field the stub has no rule for, so added fields stay valid."""
    if spec.get("enum"):
        return spec["enum"][0]
    kind = spec.get("type", "string")
    if kind in ("integer", "number"):
        return 0
    if kind == "boolean":
        return False
    if kind == "array":
        return []
    if any(word in key.lower() for word in ("process", "step", "stage")):
        for word, label in _PROCESS_WORDS:
            if word in text.lower():
                return label
        return "unknown"
    return ""


def _structured(schema: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    name = schema.get("json_schema", {}).get("name", "")
    text = _last_user_text(messages)
    if name == "deviation_record":
        lot = _LOT.search(text)
        product = re.search(r"\b(SH750|SH1200|IH1200(?:-\d+)?)\b", text)
        units = re.search(r"(\d+)\s+(?:modules|units|parts)", text)
        defect = "unknown"
        for word in ("void", "delamination", "lift-off", "crack", "leakage", "discharge"):
            if word in text.lower():
                defect = word
                break
        severity = "major" if re.search(r"stop|scrap|customer", text, re.I) else "minor"
        record = {
            "lot_id": lot.group(0) if lot else "",
            "product": product.group(0) if product else "",
            "defect": defect,
            "affected_units": int(units.group(1)) if units else 0,
            "severity": severity,
        }
        props = schema.get("json_schema", {}).get("schema", {}).get("properties", {})
        if props:
            record = {k: record.get(k, _fill_field(k, v, text)) for k, v in props.items()}
        return json.dumps(record)
    if name == "judge_verdict":
        # The three parts of the judge prompt of evaluation.judge_answer, each up to the
        # next label: the answer must not include the reference answer that follows it.
        flags = re.S | re.M
        context = re.search(r"^Context:\s*(.+?)(?=^Answer:|\Z)", text, flags)
        answer = re.search(r"^Answer:\s*(.+?)(?=^Reference answer:|\Z)", text, flags)
        reference = re.search(r"^Reference answer:\s*(.+)\Z", text, flags)
        a = _terms(answer.group(1)) if answer else set()
        r = _terms(reference.group(1)) if reference else set()
        c = _terms(context.group(1)) if context else set()
        support = len(a & c) / max(1, len(a))
        correct = len(a & r) / max(1, len(r))
        verdict = {
            "faithfulness": 1 + round(4 * min(1.0, support)),
            "correctness": 1 + round(4 * min(1.0, correct)),
            "rationale": f"{LABEL} heuristic: term overlap with context and reference.",
        }
        return json.dumps(verdict)
    if name == "translations":
        # The stand-in does not translate: it returns the questions as they came.
        try:
            questions = json.loads(text)
        except json.JSONDecodeError:
            questions = []
        return json.dumps({"questions": [str(q) for q in questions]})
    if name == "RankDocuments":
        return json.dumps({"ranked_document_ids": _ranked_ids(messages)})
    props = schema.get("json_schema", {}).get("schema", {}).get("properties", {})
    filled = {k: _fill_field(k, v, text) for k, v in props.items()}
    return json.dumps(filled)


# A numbered document of LangChain's listwise reranking request (LLMListwiseRerank).
_RANKED_DOCUMENT = re.compile(r"^Document ID: (\d+)\n```(.*?)```", re.S | re.M)


def _ranked_ids(messages: list[dict[str, Any]]) -> list[int]:
    """Sort the documents of a listwise reranking request by a fixed rule.

    The documents stand in the system message, the question in the user message. A
    document ranks by the share of the question's terms it contains, ties in the order
    given. A language model reads the documents. The stand-in only counts words.
    """
    system = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
    terms = _terms(_last_user_text(messages))
    shares = {
        int(number): len(terms & _terms(text)) / max(1, len(terms))
        for number, text in _RANKED_DOCUMENT.findall(system)
    }
    return sorted(shares, key=lambda number: (-shares[number], number))


# The request of LangChain's MultiQueryRetriever: three versions of the question, one per line.
_MULTI_QUERY = re.compile(r"generate 3 different versions of the given user\s+question", re.I)


def _tool_messages(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Map tool name -> result content for all tool results so far."""
    names: dict[str, str] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            names[call["id"]] = call["function"]["name"]
    results: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "tool":
            name = names.get(message.get("tool_call_id", ""), "")
            results[name] = str(message.get("content", ""))
    return results


_TEST_STEPS = ("isolation", "static", "dynamic", "partial_discharge", "thermal_impedance")


def _call(name: str, arguments: dict[str, Any], step: int) -> dict[str, Any]:
    digest = hashlib.sha1(f"{name}{arguments}{step}".encode()).hexdigest()[:8]
    return {"id": f"call_{digest}", "name": name, "arguments": arguments}


def _agent_step(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict:
    available = {t["function"]["name"] for t in tools}
    question = _last_user_text(messages)
    low = question.lower()
    done = _tool_messages(messages)
    step = len(done)
    lot = _LOT.search(question)
    product = re.search(r"\b(SH750|SH1200|IH1200)\b", question)
    if "search_documents" in available and "search_documents" not in done:
        filters = {"product": product.group(1)} if product else None
        args: dict[str, Any] = {"query": question, "k": 5}
        if filters:
            args["filters"] = filters
        return {"text": "", "tool_calls": [_call("search_documents", args, step)]}
    if lot and "get_lot_test_results" in available and "get_lot_test_results" not in done:
        args = {"lot_id": lot.group(0)}
        return {"text": "", "tool_calls": [_call("get_lot_test_results", args, step)]}
    # A question about failure rates or conspicuous lots of a test goes to the statistics tool
    # once it is registered (step W5.7).
    test_step = next((t for t in _TEST_STEPS if t.replace("_", " ") in low), None)
    wants_rates = test_step and ("failure rate" in low or "conspicuous" in low)
    if (
        wants_rates
        and product
        and "analyse_failure_rates" in available
        and "analyse_failure_rates" not in done
    ):
        args = {"product": product.group(1), "test_step": test_step}
        date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", question)
        if date:
            args["change_date"] = date.group(0)
        return {"text": "", "tool_calls": [_call("analyse_failure_rates", args, step)]}
    wants_tj = "junction temperature" in low or re.search(r"\btj\b", low)
    if (
        wants_tj
        and "estimate_junction_temperature" in available
        and "estimate_junction_temperature" not in done
    ):
        args = _tj_arguments(question, done.get("search_documents", ""))
        if args:
            call = _call("estimate_junction_temperature", args, step)
            return {"text": "", "tool_calls": [call]}
    wants_ticket = "ticket" in low
    if wants_ticket and "draft_quality_ticket" in available and "draft_quality_ticket" not in done:
        # A title in quotation marks and a severity named in the request are taken over.
        title = re.search(r"\btitle\s+(['\"])(.+?)\1", question)
        severity = re.search(r"\bseverity\s+(minor|major|critical)\b", low)
        default_title = f"Check lot {lot.group(0)}" if lot else "Quality check"
        args = {
            "title": title.group(2) if title else default_title,
            "description": "Drafted by the stand-in from the tool results.",
            "lot_id": lot.group(0) if lot else "",
            "severity": severity.group(1) if severity else "major",
        }
        return {"text": "", "tool_calls": [_call("draft_quality_ticket", args, step)]}
    return {"text": _final_answer(question, done, _refusal_rule(messages)), "tool_calls": []}


def _tj_arguments(question: str, search_result: str) -> dict[str, Any] | None:
    power = re.search(r"(\d+(?:\.\d+)?)\s*W\b", question)
    coolant = re.search(r"(-?\d+(?:\.\d+)?)\s*°C", question)
    rth_values = re.findall(r"(\d+\.\d+)\s*K/W", question + "\n" + search_result)
    if not (power and coolant and rth_values):
        return None
    return {
        "power_loss_w": float(power.group(1)),
        "t_coolant_c": float(coolant.group(1)),
        "rth_jc_k_per_w": float(rth_values[0]),
        "rth_ch_k_per_w": float(rth_values[1]) if len(rth_values) > 1 else 0.0,
    }


def _final_answer(question: str, done: dict[str, str], refusal: str = "") -> str:
    """Write the final answer of the agent from the tool results so far.

    If the document search found nothing and no other tool returned data, the
    stand-in replies with the refusal sentence of the system prompt, as an
    instruction-following model would.
    """
    lines = [f"{LABEL} Answer assembled from the tool results:"]
    if "search_documents" in done:
        try:
            hits = json.loads(done["search_documents"])
        except json.JSONDecodeError:
            hits = []
        if isinstance(hits, dict):
            hits = hits.get("results", [])
        context = "\n".join(f"[{h['doc_id']}] {h['text']}" for h in hits[:3])
        found = extractive_answer(question, context).replace(LABEL + " ", "")
        if refusal and len(done) == 1 and "do not contain this information" in found:
            return f"{LABEL} {refusal}"
        lines.append(found)
    if "get_lot_test_results" in done:
        try:
            lot = json.loads(done["get_lot_test_results"])
            lines.append(
                f"Lot {lot.get('lot_id')}: {lot.get('tested', 0)} modules tested, "
                f"yield {lot.get('yield_percent', 0)} %, failures by test: "
                f"{lot.get('failures_by_test', {})}."
            )
        except (json.JSONDecodeError, AttributeError):
            lines.append("The lot lookup returned no usable data.")
    if "analyse_failure_rates" in done:
        try:
            rates = json.loads(done["analyse_failure_rates"])
            lines.append(
                f"Mean failure rate {rates.get('mean_rate_percent')} %, lots out of control: "
                f"{', '.join(rates.get('out_of_control', [])) or 'none'}."
            )
        except (json.JSONDecodeError, AttributeError):
            lines.append("The statistics tool returned no usable data.")
    if "estimate_junction_temperature" in done:
        try:
            tj = json.loads(done["estimate_junction_temperature"])
            lines.append(
                f"Estimated junction temperature: {tj.get('tj_c')} °C "
                f"(margin {tj.get('margin_to_tj_max_k')} K to the limit)."
            )
        except json.JSONDecodeError:
            lines.append("The temperature estimate failed.")
    if "draft_quality_ticket" in done:
        lines.append(f"Quality ticket tool returned: {done['draft_quality_ticket'][:160]}")
    return "\n".join(lines)


def _refusal_rule(messages: list[dict[str, Any]]) -> str:
    """Return the refusal sentence that a system prompt asks for, if it names one."""
    system = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
    match = re.search(r"([A-Z][^.\"\u201c\u201d]*do not contain this information\.)", system)
    return match.group(1) if match else ""


def respond(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministic answer for one chat request.

    Args:
        payload: The body of the Chat Completions request.

    Returns:
        A dictionary with ``text`` and ``tool_calls``.
    """
    messages = payload["messages"]
    if payload.get("tools"):
        return _agent_step(messages, payload["tools"])
    if payload.get("response_format"):
        return {"text": _structured(payload["response_format"], messages), "tool_calls": []}
    user = _last_user_text(messages)
    if _MULTI_QUERY.search(user):
        question = user.rsplit("Original question:", 1)[-1].strip()
        return {"text": "\n".join(_query_variants(question)), "tool_calls": []}
    if _block_headers(user):
        return {"text": extractive_answer(_question_of(user), user), "tool_calls": []}
    refusal = _refusal_rule(messages)
    if refusal:
        # An instruction-following model obeys a refusal rule when no documents are given.
        return {"text": f"{LABEL} {refusal}", "tool_calls": []}
    text = _closed_book(_question_of(user), float(payload.get("temperature") or 0.0))
    return {"text": text, "tool_calls": []}
