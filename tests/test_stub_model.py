"""Tests for the rule-based stand-in that answers behind the mock endpoint of the tests."""

import json

from langchain_core.documents import Document
from langchain_core.messages import convert_to_openai_messages
from stub_model import LABEL, _final_answer, extractive_answer, respond

from pe_rag.agent import AGENT_ABSTAIN
from pe_rag.generation import ANSWER_PROMPT, format_context

QUESTION = "Which sinter pressure is specified for silver sintering?"
# Two context blocks in retrieval order: the process specification first, then a datasheet.
CONTEXT = (
    "[PS-101-C] Silver sintering process (Rev C)\n"
    "Sintering | Pressure | 20 MPa | ± 1 MPa | SP-02\n"
    "Sintering | Time at pressure | 180 s | ± 10 s | SP-02\n\n"
    "[DS-002-A] SH1200 datasheet (Rev A)\n"
    "Die attach | Pressure-assisted silver sintering according to PS-101\n"
)


def test_value_row_of_the_best_block_is_preferred():
    answer = extractive_answer(QUESTION, CONTEXT)
    assert answer.startswith(LABEL)
    first = answer.split("[PS-101-C]")[0]
    assert "20 MPa" in first
    assert "DS-002-A" not in answer


def test_equal_scores_keep_the_context_order():
    answer = extractive_answer(QUESTION, CONTEXT)
    assert answer.index("20 MPa") < answer.index("180 s")


def test_no_matching_sentence_gives_the_abstention():
    answer = extractive_answer("Which solder alloy is used for the baseplate?", CONTEXT)
    assert answer == f"{LABEL} The provided documents do not contain this information."


def test_agent_answer_uses_the_refusal_sentence_when_nothing_matches():
    hits = {"results": [{"doc_id": "PS-101-C", "text": "Sintering | Pressure | 20 MPa"}]}
    done = {"search_documents": json.dumps(hits)}
    answer = _final_answer("Which solder alloy is used?", done, AGENT_ABSTAIN)
    assert answer == f"{LABEL} {AGENT_ABSTAIN}"


def test_titles_and_headings_are_not_answers():
    context = (
        "[WI-201-C] Work instruction: sinter press SP-02 set-up and daily check (Rev C)\n"
        "# Work instruction: sinter press SP-02 set-up and daily check\n"
        "Verify the platen temperature of SP-02 weekly with the reference thermocouple.\n"
    )
    question = "How often must the platen temperature of sinter press SP-02 be verified?"
    answer = extractive_answer(question, context)
    assert "weekly" in answer
    assert "Work instruction" not in answer


def test_a_sentence_broken_over_two_lines_is_quoted_whole():
    # PDF text breaks long sentences; the second line goes on in lowercase.
    context = (
        "[8D-302-A] 8D report: delamination after sintering (Rev A)\n"
        "At end-of-line test 25 modules exceeded\n"
        "the thermal impedance deviation limit of 10 %; modules between 8 and 10 % had passed.\n"
    )
    answer = extractive_answer("How many modules failed the end-of-line test?", context)
    assert "exceeded the thermal impedance deviation limit of 10 %. [8D-302-A]" in answer


def test_a_repeated_sentence_is_quoted_once():
    # Overlapping chunks can repeat a row; the answer names it once.
    row = "Sintering | Pressure | 20 MPa | ± 1 MPa | SP-02\n"
    context = f"[PS-101-C] Silver sintering process (Rev C)\n{row}\n[PS-101-C] Rev C\n{row}"
    assert extractive_answer(QUESTION, context).count("20 MPa") == 1


def test_a_context_block_of_a_document_of_your_own_is_read_and_cited():
    # The ID of an own document is its file name, not a course document number.
    text = "[press_notes] press_notes | own | product: ALL | (current)\n# Cleaning\n"
    text += "The platen of press SP-09 is cleaned with isopropanol every Friday."
    metadata = {"doc_id": "press_notes", "title": "press notes", "revision": ""}
    chunk = Document(text, id="press_notes#0", metadata=metadata)
    question = "When is the platen of press SP-09 cleaned?"
    prompt = ANSWER_PROMPT.invoke({"context": format_context([chunk]), "question": question})
    answer = respond({"messages": convert_to_openai_messages(prompt.to_messages())})["text"]
    assert answer.startswith(LABEL)
    assert "every Friday. [press_notes]" in answer
    assert "product: ALL" not in answer


def test_a_bracket_at_the_start_of_a_question_is_not_a_context_block():
    messages = [{"role": "user", "content": "[draft] What does a power module do?"}]
    answer = respond({"messages": messages})["text"]
    assert "Extractive answer" not in answer
    assert "power module switches" in answer


def test_a_closed_book_question_gets_a_simulated_wrong_value():
    question = "What is the typical on-resistance of the SH1200 power module at 25 °C?"
    answer = respond({"messages": [{"role": "user", "content": question}]})["text"]
    assert "Simulated closed-book answer" in answer
    assert "1.9 mΩ" in answer
    assert "the SH1200 module is specified" in answer
    pressed = question + " Answer with the number and its unit only."
    short = respond({"messages": [{"role": "user", "content": pressed}]})["text"]
    assert short == f"{LABEL} Simulated closed-book answer: 1.9 mΩ"


def test_a_closed_book_question_about_the_short_circuit_time_gets_a_wrong_number():
    # The datasheet DS-002-B gives 2.0 µs; the stand-in simulates a plausible wrong value.
    question = "Which short-circuit withstand time is specified for the SH1200?"
    answer = respond({"messages": [{"role": "user", "content": question}]})["text"]
    assert answer.startswith(f"{LABEL} Simulated closed-book answer")
    assert "short-circuit withstand time of 10 µs" in answer


def _judge(context: str, answer: str, reference: str) -> dict:
    from pe_rag.evaluation import JUDGE_SCHEMA

    user = (
        f"Question: Which pressure?\nContext:\n{context}\n"
        f"Answer: {answer}\nReference answer: {reference}"
    )
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": JUDGE_SCHEMA["title"], "schema": JUDGE_SCHEMA, "strict": True},
    }
    payload = {"messages": [{"role": "user", "content": user}], "response_format": response_format}
    return json.loads(respond(payload)["text"])


def test_the_stand_in_judge_grades_the_answer_without_the_reference_answer():
    context = "[PS-101-B] PS-101-B\n[PS-101-B] Sinter pressure 15 MPa, hold time 240 s."
    verdict = _judge(context, "The sinter pressure is 15 MPa [PS-101-B].", "20 MPa (PS-101 Rev C).")
    # Every word of the answer stands in the context, whatever the reference answer says.
    assert verdict["faithfulness"] == 5
    # The answer gives another value than the reference answer.
    assert verdict["correctness"] < 5


def test_the_stand_in_judge_sees_words_that_the_context_lacks():
    context = "[DS-002-B] DS-002-B\n[DS-002-B] Continuous drain current 450 A."
    verdict = _judge(context, "An SH1200 module costs about 450 EUR.", "No price is documented.")
    assert verdict["faithfulness"] < 4


def test_the_temperature_question_of_step_w12_repeats_at_zero_and_varies_above():
    question = "Name one root cause of voids in a solder die attach. Answer in at most five words."

    def answers(temperature: float) -> set[str]:
        payload = {
            "messages": [{"role": "user", "content": question}],
            "temperature": temperature,
        }
        return {respond(payload)["text"] for _ in range(3)}

    assert answers(0.0) == {f"{LABEL} Insufficient solder paste volume."}
    assert len(answers(1.5)) == 3
