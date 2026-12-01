"""Tests for the offline stand-in that answers when no model endpoint is configured."""

import json

from pe_rag.agent import AGENT_ABSTAIN
from pe_rag.offline_stub import LABEL, _final_answer, extractive_answer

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
