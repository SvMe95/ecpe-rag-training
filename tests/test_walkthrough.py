"""Tests for the code viewer, the cell helpers and the charts of the walkthrough notebooks."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from pe_rag.charts import (
    abstention_errors,
    german_count,
    plot_ablation,
    plot_abstention,
    plot_agreement,
    plot_answers,
    plot_p_chart,
    plot_ranking,
    plot_rerank,
    plot_rerankers,
    plot_token_lengths,
    plot_trace,
)
from pe_rag.evaluation import ablation_order
from pe_rag.llm import get_chat_model
from pe_rag.walkthrough import (
    ask_repeatedly,
    line_with,
    locate,
    section,
    show_code,
    show_hits,
    show_lines,
    table_picture,
)


def test_locate_finds_a_method_inside_a_class() -> None:
    path, first, last = locate("retrieval", "BM25Index.score")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert path.name == "retrieval.py"
    assert lines[first - 1].strip().startswith("def score(")
    assert last > first


def test_locate_finds_a_constant() -> None:
    path, first, last = locate("generation", "ABSTAIN")
    assert path.read_text(encoding="utf-8").splitlines()[first - 1].startswith("ABSTAIN =")
    assert first == last


def test_locate_rejects_unknown_names() -> None:
    with pytest.raises(LookupError):
        locate("retrieval", "BM25Index.no_such_method")
    with pytest.raises(LookupError):
        locate("no_such_module", "anything")


def test_show_code_prints_path_line_numbers_and_a_cut_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    show_code("evaluation", "recall_at_k", max_lines=2)
    out = capsys.readouterr().out
    assert out.startswith("src/pe_rag/evaluation.py, lines ")
    assert "def recall_at_k(" in out
    assert "more lines: open src/pe_rag/evaluation.py at line" in out


# The small helpers of the walkthrough cells and the charts (decision 183).


def test_ask_repeatedly_sends_the_question_the_given_number_of_times(mock_endpoint) -> None:
    before = len(mock_endpoint.requests)
    answers = ask_repeatedly(get_chat_model(), "What does a power module do?", 1.5, times=3)
    bodies = [r["body"] for r in mock_endpoint.requests[before:]]
    assert len(answers) == 3 and all(a == a.strip() for a in answers)
    assert [b["temperature"] for b in bodies] == [1.5, 1.5, 1.5]
    assert len(set(answers)) > 1  # the stand-in varies its wording above temperature 0.2


def test_line_with_finds_the_word_and_skips_the_data_notice() -> None:
    text = "Fictional training data - not for use.\n\nSH1200 datasheet\nRth(j-f) 0.12 K/W\n"
    assert line_with(text, "rth") == "Rth(j-f) 0.12 K/W"
    assert line_with(text, "no such word") == "SH1200 datasheet"


def test_show_lines_prints_from_the_first_matching_line(capsys: pytest.CaptureFixture[str]) -> None:
    show_lines("a\nTable 1\nrow 1\nrow 2\nrow 3", "Table 1", 2)
    assert capsys.readouterr().out.split() == ["Table", "1", "row", "1"]


def test_section_prints_one_line_of_fixed_width(capsys: pytest.CaptureFixture[str]) -> None:
    section("Answer")
    section()
    titled, plain = capsys.readouterr().out.splitlines()
    assert titled.startswith("---- Answer ---")
    assert len(titled) == len(plain) == 72
    assert set(plain) == {"-"}


def hit(doc_id: str, score: float, current: bool = True) -> tuple[Document, float]:
    metadata = {
        "doc_id": doc_id,
        "is_current": current,
        "revision": doc_id[-1],
        "products": ["SH1200"],
    }
    return Document("text", id=f"{doc_id}#0", metadata=metadata), score


def test_show_hits_prints_revision_and_validity(capsys: pytest.CaptureFixture[str]) -> None:
    show_hits([hit("PS-101-C", 0.61)[0], hit("PS-101-B", 0.60, current=False)[0]])
    lines = capsys.readouterr().out.splitlines()
    assert "PS-101-C" in lines[0] and "Rev C" in lines[0] and "current: True" in lines[0]
    assert "current: False" in lines[1]


def test_abstention_errors_returns_both_kinds_of_error() -> None:
    scores = {"Q1": 0.62, "Q2": 0.48, "Q41": 0.55, "Q42": 0.40}
    refused, let_through = abstention_errors(scores, ["Q1", "Q2"], ["Q41", "Q42"], 0.5)
    assert (refused, let_through) == (["Q2"], ["Q41"])


def test_the_charts_draw_without_error(monkeypatch: pytest.MonkeyPatch) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    plot_ranking([hit("PS-101-C", 0.61), hit("PS-101-B", 0.60, current=False)], "Q")
    scores = {"Q1": 0.62, "Q2": 0.48, "Q41": 0.55, "Q42": 0.40}
    plot_abstention(scores, ["Q1", "Q2"], ["Q41", "Q42"], 0.5)
    ablation = {
        "improved": {"mrr": 0.93, "value_in_context": 24 / 26, "superseded_first": 0.0},
        "no filters": {"mrr": 0.90, "value_in_context": 24 / 26, "superseded_first": 0.05},
        "naive parser": {"mrr": 0.95, "value_in_context": 15 / 26, "superseded_first": 0.0},
    }
    # The variant that loses most comes first: values in context, then revisions, then MRR.
    assert ablation_order(ablation) == ["naive parser", "no filters", "improved"]
    plot_ablation(ablation, 26)
    plot_agreement([1, 1, 0, 1], [1, 0, 0, 1], "0,50")
    assert len(plt.get_fignums()) == 4
    plt.close("all")


def test_german_count_writes_a_point_between_thousands() -> None:
    assert german_count(18518) == "18.518"
    assert german_count(953.4) == "953"


def test_the_charts_of_decision_185_draw_without_error(monkeypatch: pytest.MonkeyPatch) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    lengths = [
        ("datasheet", "DS-002-B", 953),
        ("datasheet", "DS-001-B", 896),
        ("8d_report", "8D-302-A", 384),
    ]
    plot_token_lengths(lengths, 2500, "DS-002-B")
    plot_answers({0.0: ["voids", "voids", "voids"], 1.5: ["voids", "flux", "gas"]})
    first = [hit("DS-002-A", 0.6, current=False)[0], hit("DS-002-B", 0.5)[0]]
    second = [hit("DS-002-B", 0.9)[0], hit("DS-002-A", 0.4, current=False)[0]]
    plot_rerank({"first": first, "second": second}, "DS-002-B#0")
    plot_rerankers(
        {"no reranker": 0.94, "LLM reranker": 0.99},
        {"no reranker": (25, 26), "LLM reranker": (26, 26)},
        {"LLM reranker": (5000.0, 1.7)},
    )
    rows = [
        {"step": 1, "kind": "llm", "name": "model", "latency_s": 0.8, "tokens": 740},
        {"step": 2, "kind": "tool", "name": "lookup", "latency_s": 0.001, "tokens": 0},
    ]
    plot_trace(rows)
    assert len(plt.get_fignums()) == 5
    plt.close("all")


def test_table_picture_crops_the_table_under_its_caption() -> None:
    pytest.importorskip("pdfplumber")
    from pe_rag.config import CORPUS_DIR

    picture = table_picture(CORPUS_DIR / "DS-002-B.pdf", "Table 2")
    width, height = picture.original.size
    assert width > height > 100
    with pytest.raises(LookupError):
        table_picture(CORPUS_DIR / "DS-002-B.pdf", "Table 9")


# The steps of decision 187: reasoning, long context, questions in German, kinds of error.


def test_value_in_answer_ignores_thousands_separators_and_units() -> None:
    from pe_rag.evaluation import value_in_answer

    assert value_in_answer("4000", "The minimum pull force is 4,000 cN. [PS-103-F]")
    assert value_in_answer("205,000", "The B10 life was 205000 cycles.")
    assert value_in_answer("5", "at most 5% of the die area")
    assert not value_in_answer("5", "at most 15% of the die area")
    assert not value_in_answer("2.0", "a tSC of 2.05 µs")


def test_split_errors_sorts_answers_into_the_four_kinds() -> None:
    from pe_rag.evaluation import split_errors
    from pe_rag.generation import Answer

    def item(qid: str) -> dict:
        return {
            "id": qid,
            "question_type": "factual_table",
            "reference_answer": "20 MPa.",
            "sources": {"PS-101-C"},
        }

    with_value = Document("| Pressure | 20 MPa |", id="c#0", metadata={"doc_id": "PS-101-C"})
    without = Document("no value here", id="c#1", metadata={"doc_id": "PS-101-C"})
    answers = [
        Answer("q", "20 MPa [PS-101-C]", ["PS-101-C"], [with_value]),
        Answer("q", "15 MPa [PS-101-C]", ["PS-101-C"], [with_value]),
        Answer("q", "No information.", [], [without]),
        Answer("q", "20 MPa", [], [without]),
    ]
    kinds = split_errors([item("Q1"), item("Q2"), item("Q3"), item("Q4")], answers)
    assert kinds == {
        "number named": ["Q1"],
        "generation error": ["Q2"],
        "retrieval error": ["Q3"],
        "number named without the value row": ["Q4"],
    }


def test_translate_questions_keeps_the_order_and_checks_the_count() -> None:
    import json

    from pe_rag.walkthrough import translate_questions

    class Translator:
        """Stands in for a model whose structured output translates the first questions."""

        def __init__(self, count: int) -> None:
            self.count = count

        def with_structured_output(self, schema: dict, **options: object) -> RunnableLambda:
            def translate(prompt) -> dict:
                questions = json.loads(prompt.to_messages()[1].content)[: self.count]
                return {"questions": [f"DE {q}" for q in questions]}

            return RunnableLambda(translate)

    assert translate_questions(Translator(2), ["a", "b"]) == ["DE a", "DE b"]
    with pytest.raises(ValueError):
        translate_questions(Translator(1), ["a", "b"])


def test_the_charts_of_decision_187_draw_without_error(monkeypatch: pytest.MonkeyPatch) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pe_rag.charts import (
        GREEN,
        RED,
        plot_error_split,
        plot_languages,
        plot_long_context,
        plot_panels,
        plot_reasoning,
    )

    monkeypatch.setattr(plt, "show", lambda: None)
    plot_panels(["none", "low"], [("Tokens", [12, 55], ["12", "55"])], [RED, GREEN], "title")
    efforts = {
        "none": {"text": "96.0 %", "output": 12, "reasoning": 0, "seconds": 0.8},
        "low": {"text": "95.8 %", "output": 55, "reasoning": 35, "seconds": 1.4},
    }
    plot_reasoning(efforts, "95.8")
    runs = {
        (1, "RAG"): {"input": 1404, "seconds": 0.9, "price": 0.00015},
        (1, "all documents"): {"input": 21955, "seconds": 1.2, "price": 0.0022},
    }
    plot_long_context(runs)
    rates = {"dense": 0.95, "BM25": 0.8, "hybrid": 0.9}
    plot_languages({"Englisch": rates, "Deutsch": rates}, 40)
    kinds = {"number named": ["Q1"], "generation error": [], "retrieval error": ["Q2"]}
    plot_error_split({"baseline": kinds, "improved": kinds})
    assert len(plt.get_fignums()) == 5
    plt.close("all")


def test_with_temperature_sharpens_and_flattens() -> None:
    from pe_rag.walkthrough import with_temperature

    probabilities = {"Sil": 0.6, "Lot": 0.3, "Kup": 0.1}
    assert with_temperature(probabilities, 0.0) == {"Sil": 1.0, "Lot": 0.0, "Kup": 0.0}
    same = with_temperature(probabilities, 1.0)
    assert same == pytest.approx({"Sil": 0.6, "Lot": 0.3, "Kup": 0.1})
    flat = with_temperature(probabilities, 2.0)
    assert sum(flat.values()) == pytest.approx(1.0)
    assert flat["Sil"] < 0.6 and flat["Kup"] > 0.1
    sharp = with_temperature(probabilities, 0.5)
    assert sharp["Sil"] > 0.6
    assert with_temperature({}, 1.0) == {}


def test_next_token_probabilities_reads_logprobs() -> None:
    from pe_rag.walkthrough import next_token_probabilities

    first = next_token_probabilities(get_chat_model(), "Nenne ein Material.")
    assert list(first)[:3] == ["Sil", "L", "Lot"]
    assert len(first) == 5
    assert 0.6 < first["Sil"] < 0.65


def test_plot_next_token_draws() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from pe_rag.charts import plot_next_token

    for temperature in (0.0, 1.0, 2.0):
        plot_next_token({"Sil": 0.6, "Lot": 0.3, "Kup": 0.1}, temperature)


def test_plot_p_chart_draws_one_figure() -> None:
    import matplotlib.pyplot as plt

    from pe_rag.tools import analyse_failure_rates

    plt.close("all")
    plot_p_chart(analyse_failure_rates("SH1200", "thermal_impedance", "2026-06-01"))
    assert len(plt.get_fignums()) == 1
    plt.close("all")


def test_plot_graph_draws_the_chain_and_the_agent_with_the_path_of_a_run(monkeypatch) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pe_rag.agent import Agent, PresetConfirmer
    from pe_rag.charts import _graph_layout, plot_graph
    from pe_rag.generation import answer_chain

    monkeypatch.setattr(plt, "show", lambda: None)
    plt.close("all")
    agent = Agent(confirm=PresetConfirmer(approve=False))
    run = agent.run(
        "Draft a quality ticket for lot L2604-022 about the thermal impedance failures."
    )
    graph = agent.graph.get_graph()
    places, back = _graph_layout(graph)
    assert places["__start__"][1] == 0 and places["__end__"][1] == min(
        y for _, y in places.values()
    )
    assert ("tools", "ModelCallLimitMiddleware.before_model") in back  # the loop of the agent
    plot_graph(graph, run.path, "Agent")
    plot_graph(answer_chain().get_graph(), title="Chain")
    assert len(plt.get_fignums()) == 2
    plt.close("all")
