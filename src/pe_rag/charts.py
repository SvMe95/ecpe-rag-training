"""Charts of the walkthrough notebooks, in the look of day 1 of the ECPE course.

Day 1 shows most of its results as small charts: navy for the main series, grey for context,
red and green only for wrong and right (decision 172). The walkthroughs W2 and W4 draw four
results the same way instead of printing them as columns of numbers (decision 183): the ranking
of step W2.3, the scores and the threshold of the abstention in W2.6, the ablation of W4.4 and
the judge against the reference grades in W4.5. Decision 185 adds a chart to the other
notebooks: the token lengths of W0.4, the repeated answers of W1.2, the ranks before and after
reranking in W3.5, the three rerankers of W3.6 and the trace of W5.3. Labels are German like the
notebook texts, the code keeps English names. Step W1.2 also draws the first tokens of an
answer at the temperature of a slider (``plot_next_token``). The optional step W5.7 draws a
p-chart of the failure rate per lot (``plot_p_chart``), a control chart as on the shop floor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.documents import Document

from pe_rag.evaluation import CHART_STYLE, ablation_order, german_number

NAVY = "#1B3A6B"
GREY = "#97A1B0"
GOLD_INK = "#B88A2E"
# Red and green mark only what is wrong or right, as on day 1.
RED = "#C0392B"
GREEN = "#2E8B57"
LIGHT_RED = "#F3D3CF"
LIGHT_GREEN = "#DFEEE5"

# Colours of the distinct answers in step W1.2, after navy, gold and grey of day 1.
ANSWER_COLOURS = [NAVY, GOLD_INK, GREY, "#5C7AA8", "#D9B86C", "#5B6573", "#2B4F86", "#8A6A22"]

# German names of the document types of the corpus, as notebook W0 writes them.
DOC_TYPE_NAMES = {
    "datasheet": "Datenblatt",
    "application_note": "Application Note",
    "8d_report": "8D-Bericht",
    "process_specification": "Prozessspezifikation",
    "failure_analysis_report": "Fehleranalysebericht",
    "supplier_quality_agreement": "Qualitätssicherungsvereinbarung",
    "test_report": "Prüfbericht",
    "fmea_excerpt": "FMEA-Auszug",
    "work_instruction": "Arbeitsanweisung",
    "maintenance_log": "Wartungsprotokoll",
}

# German names of the three rankings of step W3.5 and the three variants of step W3.6.
RERANKER_NAMES = {
    "first stage, hybrid search": "Hybrid Search",
    "lexical reranker (word comparison, no model)": "Wortvergleich",
    "LLMListwiseRerank (language model, one request per question)": "gpt-6-luna",
    "no reranker": "ohne Reranker",
    "improved": "Wortvergleich",
    "LLM reranker": "gpt-6-luna",
}

# German names of the variants of step W4.4.
VARIANT_NAMES = {
    "baseline": "Baseline",
    "improved": "verbesserte Pipeline",
    "no filters": "ohne Filter",
    "no context headers": "ohne Kontext-Kopfzeile",
    "fixed chunks": "Fixed-Size Chunking",
    "naive parser": "einfacher Parser",
    "no reranker": "ohne Reranker",
    "dense only": "nur Semantic Search",
    "no per-document limit": "ohne Limit je Dokument",
}


def _german_ticks(whole: bool = False) -> object:
    """Return a tick formatter that writes axis labels as the German texts do.

    Args:
        whole: Write whole numbers with a point between thousands instead of two decimals.
    """
    from matplotlib.ticker import FuncFormatter  # imported here, like pyplot below

    if whole:
        return FuncFormatter(lambda value, _: german_count(value))
    return FuncFormatter(lambda value, _: german_number(value, 2))


def german_count(value: float) -> str:
    """Return a whole number with a point between thousands, as the German texts write it."""
    return f"{round(value):,}".replace(",", ".")


def plot_token_lengths(
    lengths: Sequence[tuple[str, str, int]], prompt_tokens: int, longest: str
) -> None:
    """Draw the tokens of every document by type, and one document against the whole corpus.

    Args:
        lengths: Document type, document ID and estimated tokens of every document.
        prompt_tokens: Estimated tokens of the prompt that holds all documents.
        longest: Label of the longest document, for example its ID.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    by_type: dict[str, list[int]] = {}
    for doc_type, _, tokens in lengths:
        by_type.setdefault(doc_type, []).append(tokens)
    order = sorted(by_type, key=lambda t: sorted(by_type[t])[len(by_type[t]) // 2], reverse=True)
    every = sorted(tokens for *_, tokens in lengths)
    with plt.rc_context(CHART_STYLE):
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(10, 6.2), gridspec_kw={"height_ratios": [3, 1]}
        )
        for y, doc_type in enumerate(order):
            values = sorted(by_type[doc_type])
            top.scatter(values, [y] * len(values), s=40, color=NAVY, alpha=0.75, zorder=3)
            middle = values[len(values) // 2]
            top.plot([middle, middle], [y - 0.32, y + 0.32], color=GOLD_INK, linewidth=2.5)
        top.set_yticks(range(len(order)), [DOC_TYPE_NAMES.get(t, t) for t in order])
        top.invert_yaxis()
        top.tick_params(axis="y", length=0)
        top.set_xlim(0, max(every) * 1.08)
        top.xaxis.set_major_formatter(_german_ticks(whole=True))
        top.set_title(
            "Geschätzte Tokens je Dokument: ein Punkt je Dokument, Strich beim Median",
            loc="left",
            fontsize=11,
            color="#333333",
        )
        labels = [f"längstes Dokument ({longest})", f"Prompt mit allen {len(every)} Dokumenten"]
        values = [max(every), prompt_tokens]
        bars = bottom.barh(labels, values, color=[GREY, NAVY], height=0.6)
        bottom.bar_label(bars, labels=[german_count(v) for v in values], fontsize=10, padding=3)
        bottom.invert_yaxis()
        bottom.set_xlim(0, prompt_tokens * 1.12)
        bottom.xaxis.set_major_formatter(_german_ticks(whole=True))
        bottom.tick_params(axis="y", length=0)
        bottom.set_title("Input-Tokens im Prompt", loc="left", fontsize=11, color="#333333")
        fig.tight_layout()
        plt.show()


def plot_answers(answers: Mapping[float, Sequence[str]]) -> None:
    """Draw repeated answers as dots, one row per temperature and one colour per distinct answer.

    Equal texts share a colour and a letter. The legend below the chart lists each answer once.

    Args:
        answers: The answers of each temperature, in the order they came.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    distinct: list[str] = []
    for texts in answers.values():
        for text in texts:
            if text not in distinct:
                distinct.append(text)
    letters = {text: chr(ord("A") + i) for i, text in enumerate(distinct)}
    colours = {text: ANSWER_COLOURS[i % len(ANSWER_COLOURS)] for i, text in enumerate(distinct)}
    temperatures = list(answers)
    longest = max(len(texts) for texts in answers.values())
    legend_height = 0.3 * len(distinct) + 0.2  # inches below the dots
    height = 0.8 * len(temperatures) + legend_height + 1.2
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(min(10.0, 3.6 + 0.75 * longest), height))
        for y, temperature in enumerate(temperatures):
            for x, text in enumerate(answers[temperature], start=1):
                ax.scatter(x, y, s=420, color=colours[text], zorder=3)
                ax.text(
                    x,
                    y,
                    letters[text],
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=10,
                    fontweight="bold",
                    zorder=4,
                )
            count = len(set(answers[temperature]))
            ax.text(
                longest + 0.6,
                y,
                f"{count} verschieden",
                va="center",
                fontsize=10,
                color="#333333",
            )
        ax.set_yticks(
            range(len(temperatures)),
            [f"Temperatur {german_number(t, 1)}" for t in temperatures],
        )
        ax.set_xticks(range(1, longest + 1), [f"{x}." for x in range(1, longest + 1)])
        ax.set_xlim(0.4, longest + 2.0)
        ax.set_ylim(len(temperatures) - 0.4, -0.6)
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Antwort")
        legend = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markersize=10,
                color=colours[text],
                label=f"{letters[text]}  {text[:80]}",
            )
            for text in distinct
        ]
        fig.legend(handles=legend, loc="lower left", ncol=1, fontsize=9, bbox_to_anchor=(0.02, 0))
        fig.tight_layout(rect=(0, legend_height / height, 1, 1))
        plt.show()


def plot_ranking(results: Sequence[tuple[Document, float]], title: str) -> None:
    """Draw the chunks of a search as bars: navy for current documents, red for superseded ones.

    Args:
        results: Pairs of chunk and score, best first, as ``similarity_search_with_score``
            returns them. Each chunk carries ``doc_id`` and ``is_current`` in its metadata.
        title: The line above the chart, for example the question.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    labels = [f"{rank}. {doc.metadata['doc_id']}" for rank, (doc, _) in enumerate(results, 1)]
    scores = [score for _, score in results]
    current = [bool(doc.metadata.get("is_current", True)) for doc, _ in results]
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(9, 0.42 * len(results) + 1.2))
        bars = ax.barh(labels, scores, color=[NAVY if c else RED for c in current], height=0.65)
        ax.bar_label(bars, labels=[german_number(s, 3) for s in scores], fontsize=9, padding=3)
        ax.invert_yaxis()  # rank 1 at the top
        low = min(scores)
        ax.set_xlim(max(0.0, low - 0.1), max(scores) + 0.06)
        ax.set_xlabel("Cosine Similarity")
        ax.xaxis.set_major_formatter(_german_ticks())
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", fontsize=11, color="#333333")
        legend = [
            plt.Rectangle((0, 0), 1, 1, color=NAVY, label="gültige Revision"),
            plt.Rectangle((0, 0), 1, 1, color=RED, label="veraltete Revision"),
        ]
        fig.legend(handles=legend, loc="lower center", ncol=2)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        plt.show()


def abstention_errors(
    top_scores: dict[str, float], answerable: list[str], unanswerable: list[str], threshold: float
) -> tuple[list[str], list[str]]:
    """Return the two kinds of error of a threshold.

    Args:
        top_scores: The best retrieval score of each test question, by question ID.
        answerable: IDs of the questions the documents answer.
        unanswerable: IDs of the questions they do not answer.
        threshold: Questions whose best score lies below it are refused.

    Returns:
        The answerable questions that are refused and the unanswerable ones let through.
    """
    refused = [qid for qid in answerable if top_scores[qid] < threshold]
    let_through = [qid for qid in unanswerable if top_scores[qid] >= threshold]
    return refused, let_through


def plot_abstention(
    top_scores: dict[str, float], answerable: list[str], unanswerable: list[str], threshold: float
) -> None:
    """Draw the best score of every test question in two rows, with the threshold as a line.

    Each dot is one question. Dots on the wrong side of the line carry a red ring: answerable
    questions that are refused and unanswerable questions that are let through.

    Args:
        top_scores: The best retrieval score of each test question, by question ID.
        answerable: IDs of the questions the documents answer.
        unanswerable: IDs of the questions they do not answer.
        threshold: The threshold of the abstention.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    refused, let_through = abstention_errors(top_scores, answerable, unanswerable, threshold)
    wrong = set(refused) | set(let_through)
    rows = [
        (1, answerable, NAVY, f"beantwortbar ({len(answerable)})"),
        (0, unanswerable, GOLD_INK, f"unbeantwortbar ({len(unanswerable)})"),
    ]
    scores = list(top_scores.values())
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(10, 3.2))
        low, high = min(scores) - 0.03, max(scores) + 0.03
        ax.axvspan(low, threshold, color="#F2F3F6", zorder=0)
        for y, group, colour, _ in rows:
            # A small vertical offset per question keeps equal scores apart.
            offsets = [((i % 5) - 2) * 0.06 for i in range(len(group))]
            xs = [top_scores[qid] for qid in group]
            ax.scatter(xs, [y + o for o in offsets], s=48, color=colour, zorder=3)
            ring = [
                (x, y + o) for x, o, qid in zip(xs, offsets, group, strict=True) if qid in wrong
            ]
            if ring:
                ax.scatter(
                    *zip(*ring, strict=True),
                    s=150,
                    facecolors="none",
                    edgecolors=RED,
                    linewidths=1.8,
                    zorder=4,
                )
        ax.axvline(threshold, color=NAVY, linewidth=2.5, zorder=2)
        ax.text(
            threshold + 0.004,
            1.42,
            f"Schwelle {german_number(threshold, 3)}",
            ha="left",
            color=NAVY,
            fontsize=10,
            fontweight="bold",
        )
        ax.text(low + 0.005, -0.45, "Abstention ohne Modellaufruf", color="#555555", fontsize=9)
        ax.text(
            high - 0.005, -0.45, "Frage geht an das Modell", color="#555555", fontsize=9, ha="right"
        )
        ax.set_yticks([y for y, *_ in rows], [label for *_, label in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlim(low, high)
        ticks = [round(t / 100, 2) for t in range(int(low * 100) // 5 * 5 + 5, int(high * 100), 5)]
        ax.set_xticks(ticks, [german_number(t, 2) for t in ticks])
        ax.set_xlabel("bester Score des Retrievals")
        ax.spines["left"].set_visible(False)
        ax.set_title(
            f"abgelehnt: {len(refused)} von {len(answerable)} beantwortbaren Fragen, "
            f"durchgelassen: {len(let_through)} von {len(unanswerable)} unbeantwortbaren",
            loc="left",
            fontsize=11,
            color="#333333",
        )
        fig.tight_layout()
        plt.show()


def plot_ablation(ablation: dict[str, dict[str, float]], asked: int) -> None:
    """Draw the ablation of step W4.4: the value in context and the change of the MRR.

    The rows follow ``ablation_order``, the variant that loses most at the top.

    Args:
        ablation: The averaged metrics of each variant, among them ``"improved"``, with the keys
            ``"mrr"``, ``"superseded_first"`` and ``"value_in_context"``.
        asked: Number of test questions whose reference answer starts with a value.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    base = ablation["improved"]["mrr"]
    order = ablation_order(ablation)
    names = [VARIANT_NAMES.get(name, name) for name in order]
    changes = [ablation[name]["mrr"] - base for name in order]
    found = [round(ablation[name]["value_in_context"] * asked) for name in order]
    with plt.rc_context(CHART_STYLE):
        fig, (left, right) = plt.subplots(
            1,
            2,
            figsize=(11, 0.45 * len(order) + 1.6),
            sharey=True,
            gridspec_kw={"width_ratios": [2, 3]},
        )
        best = max(found)
        colours = [
            NAVY if name == "improved" else (RED if n < best else GREY)
            for name, n in zip(order, found, strict=True)
        ]
        bars = left.barh(names, found, color=colours, height=0.6)
        left.bar_label(bars, labels=[f"{n} von {asked}" for n in found], fontsize=9, padding=3)
        left.set_xlim(0, asked * 1.35)
        left.set_xticks([])
        left.invert_yaxis()
        left.tick_params(axis="y", length=0)
        left.spines["bottom"].set_visible(False)
        left.set_title("Wert im Kontext", loc="left", fontsize=11, color="#333333")
        colours = [
            NAVY if name == "improved" else (RED if c < 0 else GREY)
            for name, c in zip(order, changes, strict=True)
        ]
        bars = right.barh(names, changes, color=colours, height=0.6)
        right.bar_label(
            bars, labels=[f"{c:+.3f}".replace(".", ",") for c in changes], fontsize=9, padding=3
        )
        right.axvline(0, color="#555555", linewidth=1)
        spread = max(abs(c) for c in changes) + 0.04
        right.set_xlim(-spread, spread)
        right.xaxis.set_major_formatter(_german_ticks())
        right.tick_params(axis="y", length=0)
        right.set_title(
            "Änderung der MRR gegenüber der verbesserten Pipeline",
            loc="left",
            fontsize=11,
            color="#333333",
        )
        fig.tight_layout()
        plt.show()


def plot_agreement(judge: list[int], reference: list[int], kappa_text: str) -> None:
    """Draw judge against reference as a 2 x 2 table of counts, as day 1 draws a confusion matrix.

    Args:
        judge: 1 if the judge counts an answer as faithful, else 0, per answer.
        reference: The same from the reference grades of experts.
        kappa_text: Cohen's kappa as it should be printed in the title.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    cells = {
        (1, 1): ("beide: belegt", LIGHT_GREEN, GREEN),
        (1, 0): ("Judge zu streng", LIGHT_RED, RED),
        (0, 1): ("Judge zu nachsichtig", LIGHT_RED, RED),
        (0, 0): ("beide: nicht belegt", LIGHT_GREEN, GREEN),
    }
    agree = sum(a == b for a, b in zip(judge, reference, strict=True))
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for (ref, jud), (label, fill, ink) in cells.items():
            count = sum(1 for r, j in zip(reference, judge, strict=True) if (r, j) == (ref, jud))
            x, y = (0 if jud else 1), (0 if ref else 1)
            ax.add_patch(plt.Rectangle((x + 0.03, y + 0.03), 0.94, 0.94, color=fill))
            ax.text(
                x + 0.5,
                y + 0.45,
                str(count),
                ha="center",
                va="center",
                fontsize=26,
                fontweight="bold",
                color=ink,
            )
            ax.text(
                x + 0.5, y + 0.78, label, ha="center", va="center", fontsize=10, color="#333333"
            )
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        ax.set_xticks([0.5, 1.5], ["Judge: belegt", "Judge: nicht belegt"])
        ax.set_yticks([0.5, 1.5], ["Referenz: belegt", "Referenz: nicht belegt"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(
            f"Übereinstimmung {agree} von {len(judge)}, Kappa {kappa_text}",
            fontsize=11,
            color=NAVY,
            fontweight="bold",
            pad=28,
        )
        fig.tight_layout()
        plt.show()


def plot_rerank(
    orders: Mapping[str, Sequence[Document]], answer_chunk: str | None, shown: int = 10
) -> None:
    """Draw the ranks of the same chunks in several rankings and join them with lines.

    The chunk with the answer is drawn green and thick, chunks of superseded revisions red, the
    rest grey. A chunk ranked below ``shown`` ends in the row under the last rank.

    Args:
        orders: The rankings by name, each a list of chunks, best first.
        answer_chunk: The ID of the chunk that holds the answer, if one does.
        shown: Number of ranks to draw.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    names = list(orders)
    ranks = [{doc.id: rank for rank, doc in enumerate(docs, 1)} for docs in orders.values()]
    chunks = {doc.id: doc for docs in orders.values() for doc in docs}
    below = shown + 1  # the row of all chunks below the shown ranks
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(10, 0.4 * shown + 2.0))
        drawn = [cid for cid in chunks if any(r.get(cid, below) <= shown for r in ranks)]
        # The highlighted lines last, so that they lie on top.
        drawn.sort(key=lambda cid: (cid == answer_chunk, not chunks[cid].metadata["is_current"]))
        for cid in drawn:
            chunk = chunks[cid]
            ys = [min(r.get(cid, below), below) for r in ranks]
            if cid == answer_chunk:
                colour, width, z = GREEN, 3.5, 6
            elif not chunk.metadata.get("is_current", True):
                colour, width, z = RED, 1.3, 4
            else:
                colour, width, z = GREY, 1.0, 2
            ax.plot(range(len(names)), ys, color=colour, linewidth=width, zorder=z, alpha=0.9)
            ax.scatter(range(len(names)), ys, s=30, color=colour, zorder=z)
            for x, y in enumerate(ys):
                if y <= shown:
                    ax.text(
                        x + 0.05,
                        y,
                        chunk.metadata["doc_id"],
                        fontsize=8,
                        va="center",
                        color=colour if colour != GREY else "#555555",
                        fontweight="bold" if cid == answer_chunk else "normal",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.9},
                        zorder=z + 1,
                    )
        ax.axhspan(0.5, 5.5, color="#F2F3F6", zorder=0)
        ax.set_ylim(below + 0.5, 0.4)
        ticks = [*range(1, shown + 1), below]
        ax.set_yticks(ticks, [f"Rang {r}" for r in range(1, shown + 1)] + [f"unter Rang {shown}"])
        ax.set_xticks(range(len(names)), [RERANKER_NAMES.get(n, n) for n in names])
        ax.xaxis.tick_top()
        ax.set_xlim(-0.15, len(names) - 0.45)
        ax.tick_params(length=0)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(False)
        legend = [
            plt.Line2D([0], [0], color=GREEN, linewidth=3.5, label="Chunk mit der Antwort"),
            plt.Line2D([0], [0], color=RED, linewidth=1.3, label="veraltete Revision"),
            plt.Line2D([0], [0], color=GREY, linewidth=1.0, label="gültige Revision"),
            plt.Rectangle((0, 0), 1, 1, color="#F2F3F6", label="Ränge 1 bis 5 im Kontext"),
        ]
        fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=9)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        plt.show()


def plot_rerankers(
    mrr: Mapping[str, float],
    values: Mapping[str, tuple[int, int]],
    cost: Mapping[str, tuple[float, float]],
) -> None:
    """Draw the variants of step W3.6 side by side: MRR, values in context, tokens and seconds.

    Args:
        mrr: The MRR of each variant.
        values: Found and asked values in context of each variant.
        cost: Tokens and seconds per question of the variants whose reranker is a model.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    names = list(mrr)
    labels = [RERANKER_NAMES.get(n, n) for n in names]
    best = max(mrr, key=lambda n: mrr[n])
    asked = max(a for _, a in values.values())
    panels: list[tuple[str, list[float], list[str], float | None]] = [
        ("MRR", [mrr[n] for n in names], [german_number(mrr[n], 3) for n in names], 1.0),
        (
            "Wert im Kontext",
            [values[n][0] for n in names],
            [f"{values[n][0]} von {values[n][1]}" for n in names],
            asked,
        ),
        (
            "Tokens je Frage für das Reranking",
            [cost[n][0] if n in cost else 0.0 for n in names],
            [german_count(cost[n][0]) if n in cost else "kein Modell" for n in names],
            None,
        ),
        (
            "Sekunden je Frage für das Reranking",
            [cost[n][1] if n in cost else 0.0 for n in names],
            [german_number(cost[n][1], 1) if n in cost else "kein Modell" for n in names],
            None,
        ),
    ]
    with plt.rc_context(CHART_STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
        for ax, (title, heights, texts, top) in zip(axes, panels, strict=True):
            colours = [NAVY if n == best else GREY for n in names]
            bars = ax.barh(labels, heights, color=colours, height=0.6)
            ax.bar_label(bars, labels=texts, fontsize=9, padding=3)
            limit = top if top is not None else (max(heights) or 1.0)
            ax.set_xlim(0, limit * 1.45)
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_title(title, loc="left", fontsize=10, color="#333333")
        axes[0].invert_yaxis()
        fig.tight_layout()
        plt.show()


def plot_trace(rows: Sequence[Mapping[str, Any]]) -> None:
    """Draw a trace as a timeline: one bar per model call, tool call and check.

    Args:
        rows: The rows of ``Tracer.rows()``, with ``kind``, ``name``, ``latency_s`` and
            ``tokens``.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    colours = {"llm": NAVY, "tool": GOLD_INK, "check": GREY}
    kinds = {"llm": "Modellaufruf", "tool": "Tool Call", "check": "Ausgabeprüfung"}
    total = sum(row["latency_s"] for row in rows) or 1.0
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.5))
        start = 0.0
        for y, row in enumerate(rows):
            seconds = row["latency_s"]
            colour = colours.get(row["kind"], GREY)
            ax.barh(y, max(seconds, total * 0.004), left=start, color=colour, height=0.55)
            if seconds >= 0.1:
                took = f"{german_number(seconds, 1)} s"
            else:
                took = f"{seconds * 1000:.0f} ms"
            text = took + (f", {german_count(row['tokens'])} Tokens" if row["tokens"] else "")
            ax.text(
                start + max(seconds, total * 0.004) + total * 0.01,
                y,
                text,
                va="center",
                fontsize=9,
                color="#333333",
            )
            start += seconds
        ax.set_yticks(
            range(len(rows)),
            [
                f"{row['step']}. {kinds.get(row['kind'], row['kind'])}: {row['name']}"
                for row in rows
            ],
        )
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, total * 1.3)
        ax.xaxis.set_major_formatter(_german_ticks())
        ax.set_xlabel("Sekunden seit Beginn des Laufs")
        ax.set_title(
            f"{len(rows)} Ereignisse, {german_number(total, 2)} s",
            loc="left",
            fontsize=11,
            color="#333333",
        )
        fig.tight_layout()
        plt.show()


def plot_next_token(probabilities: Mapping[str, float], temperature: float) -> None:
    """Draw the probabilities of the most likely first tokens at one temperature (step W1.2).

    The bars show the tokens the API returned, rescaled with ``with_temperature`` so that
    they sum to 100 %. The most likely token is navy, the others grey.

    Args:
        probabilities: Token -> probability at temperature 1, the most likely first.
        temperature: The temperature of the chart, 0 to 2.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    from pe_rag.walkthrough import with_temperature

    scaled = with_temperature(probabilities, temperature)
    tokens = [f"„{token}“" for token in scaled]
    values = [100 * p for p in scaled.values()]
    best = max(scaled.values(), default=0.0)
    colours = [NAVY if p == best else GREY for p in scaled.values()]
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(7.0, 0.5 * len(tokens) + 1.2))
        bars = ax.barh(tokens, values, color=colours, height=0.6)
        ax.bar_label(bars, labels=[f"{german_number(v, 1)} %" for v in values], padding=3)
        ax.set_xlim(0, 118)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis()
        note = " (nur das wahrscheinlichste Token)" if temperature <= 0 else ""
        ax.set_title(
            f"Erstes Token bei Temperatur {german_number(temperature, 1)}{note}",
            loc="left",
            fontsize=10,
            color="#333333",
        )
        fig.tight_layout()
        plt.show()


def plot_panels(
    labels: Sequence[str],
    panels: Sequence[tuple[str, Sequence[float], Sequence[str]]],
    colours: Sequence[str],
    title: str = "",
) -> None:
    """Draw several measures of the same variants side by side, one panel of bars per measure.

    Steps W1.6 and W2.7 compare a few variants by tokens, seconds and price this way.

    Args:
        labels: The variants, one row each, from top to bottom.
        panels: Title, values and printed labels of each measure.
        colours: The colour of each row, the same in every panel.
        title: An optional line above the panels.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    with plt.rc_context(CHART_STYLE):
        fig, axes = plt.subplots(
            1, len(panels), figsize=(3.6 * len(panels) + 1.6, 0.6 * len(labels) + 1.4), sharey=True
        )
        axes = list(axes) if len(panels) > 1 else [axes]
        for ax, (name, values, texts) in zip(axes, panels, strict=True):
            bars = ax.barh(list(labels), list(values), color=list(colours), height=0.6)
            ax.bar_label(bars, labels=list(texts), fontsize=9, padding=3)
            ax.set_xlim(0, (max(values) or 1.0) * 1.5)
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_title(name, loc="left", fontsize=10, color="#333333")
        axes[0].invert_yaxis()
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=11, color="#333333")
        fig.tight_layout()
        plt.show()


def plot_reasoning(efforts: Mapping[str, Mapping[str, Any]], expected: str) -> None:
    """Draw output tokens and seconds of one question at several reasoning efforts (step W1.6).

    Args:
        efforts: For each reasoning effort the answer ``text``, its ``output`` tokens, the
            ``reasoning`` tokens among them and the ``seconds`` of the request.
        expected: The right result. A row is green if its answer contains it, otherwise red.
    """
    results = list(efforts.values())
    plot_panels(
        [f"Reasoning {effort}" for effort in efforts],
        [
            (
                "Output-Tokens (davon Reasoning)",
                [r["output"] for r in results],
                [f"{r['output']} ({r['reasoning']})" for r in results],
            ),
            (
                "Sekunden",
                [r["seconds"] for r in results],
                [german_number(r["seconds"], 1) for r in results],
            ),
        ],
        [GREEN if expected in r["text"] else RED for r in results],
    )


def plot_long_context(runs: Mapping[tuple[int, str], Mapping[str, Any]]) -> None:
    """Draw input tokens, seconds and price of RAG against the whole corpus (step W2.7).

    Args:
        runs: For each pair of question number and variant (``"RAG"`` or another name for
            all documents) the ``input`` tokens, the ``seconds`` and the ``price`` in USD of
            the request.
    """
    results = list(runs.values())
    prices = [1000 * r["price"] for r in results]
    plot_panels(
        [f"Frage {n}, {'RAG' if name == 'RAG' else 'alle Dokumente'}" for n, name in runs],
        [
            (
                "Input-Tokens",
                [r["input"] for r in results],
                [german_count(r["input"]) for r in results],
            ),
            (
                "Sekunden",
                [r["seconds"] for r in results],
                [german_number(r["seconds"], 1) for r in results],
            ),
            ("USD je 1.000 Fragen", prices, [german_number(price, 2) for price in prices]),
        ],
        [NAVY if name == "RAG" else GOLD_INK for _, name in runs],
    )


def plot_languages(hit_rates: Mapping[str, Mapping[str, float]], asked: int) -> None:
    """Draw the hit rate of each search method for the questions in two languages (step W3.7).

    Args:
        hit_rates: The hit rate at 5 of each method, by language, such as
            ``{"Englisch": {"dense": 1.0, ...}, "Deutsch": {...}}``.
        asked: Number of questions behind each hit rate.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    names = {"dense": "Semantic Search", "BM25": "Keyword Search (BM25)", "hybrid": "Hybrid Search"}
    languages = list(hit_rates)
    methods = list(next(iter(hit_rates.values())))
    colours = [NAVY, GOLD_INK, GREY]
    width = 0.8 / len(languages)
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(9, 3.8))
        for i, language in enumerate(languages):
            xs = [m + i * width for m in range(len(methods))]
            found = [round(hit_rates[language][m] * asked) for m in methods]
            bars = ax.bar(xs, found, width=width * 0.92, color=colours[i % 3], label=language)
            ax.bar_label(bars, labels=[f"{n} von {asked}" for n in found], fontsize=9, padding=3)
        ax.set_xticks(
            [m + width * (len(languages) - 1) / 2 for m in range(len(methods))],
            [names.get(m, m) for m in methods],
        )
        ax.set_ylim(0, asked * 1.18)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.set_title(
            "Fragen mit einem relevanten Dokument unter den ersten fünf Treffern",
            loc="left",
            fontsize=11,
            color="#333333",
        )
        ax.legend(loc="upper right", ncol=len(languages))
        fig.tight_layout()
        plt.show()


def plot_error_split(kinds: Mapping[str, Mapping[str, Sequence[str]]]) -> None:
    """Draw the four outcomes of the value questions as a 2 x 2 table per pipeline (step W4.3).

    Args:
        kinds: The question IDs of each outcome of ``evaluation.ERROR_KINDS``, by pipeline.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    cells = {
        "number named": (0, 0, "Zahl genannt", LIGHT_GREEN, GREEN),
        "generation error": (0, 1, "Generierungsfehler", LIGHT_RED, RED),
        "number named without the value row": (
            1,
            0,
            "Zahl genannt ohne Wertzeile",
            "#ECEEF2",
            "#555555",
        ),
        "retrieval error": (1, 1, "Retrieval-Fehler", LIGHT_RED, RED),
    }
    with plt.rc_context(CHART_STYLE):
        fig, axes = plt.subplots(1, len(kinds), figsize=(5.6 * len(kinds), 4.4))
        axes = list(axes) if len(kinds) > 1 else [axes]
        for ax, (name, outcome) in zip(axes, kinds.items(), strict=True):
            total = sum(len(ids) for ids in outcome.values())
            for kind, (y, x, label, fill, ink) in cells.items():
                count = len(outcome.get(kind, []))
                ax.add_patch(plt.Rectangle((x + 0.03, y + 0.03), 0.94, 0.94, color=fill))
                ax.text(
                    x + 0.5,
                    y + 0.45,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=24,
                    fontweight="bold",
                    color=ink,
                )
                ax.text(x + 0.5, y + 0.8, label, ha="center", va="center", fontsize=10)
            ax.set_xlim(0, 2)
            ax.set_ylim(2, 0)
            ax.set_xticks([0.5, 1.5], ["Wert in der Antwort", "Wert fehlt in der Antwort"])
            ax.set_yticks([0.5, 1.5], ["Wert im Kontext", "Wert nicht\nim Kontext"])
            ax.xaxis.tick_top()
            ax.tick_params(length=0)
            for side in ("left", "bottom", "top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_title(
                f"{VARIANT_NAMES.get(name, name)}, {total} Wertfragen",
                fontsize=11,
                color=NAVY,
                fontweight="bold",
                pad=26,
            )
        fig.tight_layout()
        plt.show()


# German names of the end-of-line test steps, for the p-chart of step W5.7.
TEST_STEP_NAMES = {
    "isolation": "Isolationsprüfung",
    "static": "statische Prüfung",
    "dynamic": "dynamische Prüfung",
    "partial_discharge": "Teilentladungsprüfung",
    "thermal_impedance": "Prüfung der thermischen Impedanz",
}
MONTHS = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]


def plot_p_chart(result: Mapping[str, Any]) -> None:
    """Draw the p-chart of ``tools.analyse_failure_rates``: failure rate per lot (step W5.7).

    The dots are the lots in the order they started, the grey line the mean rate and the gold
    steps the upper control limit, which is wider for smaller lots. Lots above the limit are red
    and named. A dashed line marks the change date, if the result has one.

    Args:
        result: The result of ``analyse_failure_rates``.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts

    lots = list(result["per_lot"])
    xs = list(range(len(lots)))
    rates = [lot["rate_percent"] for lot in lots]
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.plot(xs, rates, color=NAVY, linewidth=0.8, alpha=0.5)
        ax.scatter(
            xs,
            rates,
            s=22,
            zorder=3,
            color=[RED if lot["out_of_control"] else NAVY for lot in lots],
        )
        ax.step(
            xs,
            [lot["upper_limit_percent"] for lot in lots],
            where="mid",
            color=GOLD_INK,
            linewidth=1.2,
            label="obere Eingriffsgrenze (3 Sigma)",
        )
        ax.axhline(
            result["mean_rate_percent"],
            color=GREY,
            linewidth=1.2,
            label=f"Mittelwert {german_number(result['mean_rate_percent'], 2)} %",
        )
        for x, lot in zip(xs, lots, strict=True):
            if lot["out_of_control"]:
                ax.annotate(
                    lot["lot_id"],
                    (x, lot["rate_percent"]),
                    textcoords="offset points",
                    xytext=(6, 2),
                    fontsize=9,
                    color=RED,
                )
        change = result.get("change_date")
        if change:
            after = [x for x, lot in zip(xs, lots, strict=True) if lot["start_date"] >= change]
            first_after = after[0] if after else None
            if first_after is not None:
                ax.axvline(first_after - 0.5, color="#555555", linestyle="--", linewidth=1)
                day = f"{int(change[8:10])}. {MONTHS[int(change[5:7]) - 1]}"
                ax.text(
                    first_after - 0.3,
                    max(rates) * 0.97,
                    f"Änderung am {day}",
                    fontsize=9,
                    color="#555555",
                    va="top",
                )
        # One tick at the first lot of each month.
        ticks, labels, seen = [], [], set()
        for x, lot in zip(xs, lots, strict=True):
            month = lot["start_date"][:7]
            if month not in seen:
                seen.add(month)
                ticks.append(x)
                labels.append(MONTHS[int(month[5:7]) - 1])
        ax.set_xticks(ticks, labels)
        ax.set_xlim(-1, len(lots))
        ax.set_ylim(0, max(rates) * 1.12)
        ax.yaxis.set_major_formatter(_german_ticks())
        ax.set_ylabel("Ausfallrate je Los in %")
        step = TEST_STEP_NAMES.get(result["test_step"], result["test_step"])
        ax.set_title(
            f"{result['product']}, {step}: {result['lots']} Lose, "
            f"{german_count(result['failed'])} von {german_count(result['tested'])} Modulen "
            "ausgefallen",
            loc="left",
            fontsize=11,
            color="#333333",
        )
        ax.legend(loc="upper right", fontsize=9)
        fig.tight_layout()
        plt.show()


# German names of the nodes of the RAG chain (step W2.4) and of the agent (step W5.3), each
# with the name of the LangChain building block below it.
GRAPH_LABELS = {
    "__start__": ("Frage", ""),
    "__end__": ("Antwort", ""),
    "model": ("Modell", "ChatOpenAI"),
    "tools": ("Tools", "mit ToolGuard"),
    "ModelCallLimitMiddleware.before_model": ("Schrittgrenze vor dem Modell", "ModelCallLimit"),
    "ModelCallLimitMiddleware.after_model": ("Schrittgrenze nach dem Modell", "ModelCallLimit"),
    "HumanInTheLoopMiddleware.after_model": ("Freigabe durch eine Person", "HumanInTheLoop"),
    "OutputCheck.after_agent": ("Ausgabeprüfung", "OutputCheck"),
    "Parallel<context,question>Input": ("Frage", ""),
    "VectorStoreRetriever": ("Semantic Search", "VectorStoreRetriever"),
    "retrieve": ("Retrieval", "RagPipeline.retrieve"),
    "format_context": ("Kontextblöcke", "format_context"),
    "Passthrough": ("Frage unverändert", "RunnablePassthrough"),
    "Parallel<context,question>Output": ("Kontext und Frage", ""),
    "ChatPromptTemplate": ("Prompt", "ChatPromptTemplate"),
    "ChatOpenAI": ("Modell", "ChatOpenAI"),
    "StrOutputParser": ("Antworttext", "StrOutputParser"),
    "StrOutputParserOutput": ("Antwort", ""),
}


def _graph_layout(graph: Any) -> tuple[dict[str, tuple[float, float]], set[tuple[str, str]]]:
    """Place the nodes of a graph in rows from top to bottom and find the edges back up.

    An edge back up closes a loop, for example from the tools back to the model. Without
    those edges the graph has no loop, and each node goes one row below the lowest of its
    predecessors. The longest way from start to end stands in the middle column.
    """
    nodes = list(graph.nodes)
    children: dict[str, list[str]] = {n: [] for n in nodes}
    for edge in graph.edges:
        children[edge.source].append(edge.target)
    incoming = {edge.target for edge in graph.edges}
    start = next((n for n in nodes if graph.nodes[n].name == "__start__"), None)
    start = start or next(n for n in nodes if n not in incoming)
    # A depth-first walk: an edge to a node that is still open closes a loop.
    back: set[tuple[str, str]] = set()
    order: list[str] = []
    state: dict[str, int] = {}

    def walk(node: str) -> None:
        state[node] = 1
        for child in children[node]:
            if state.get(child) == 1:
                back.add((node, child))
            elif child not in state:
                walk(child)
        state[node] = 2
        order.append(node)

    walk(start)
    order.reverse()  # every node after its predecessors
    row = dict.fromkeys(order, 0)
    before: dict[str, str] = {}
    for node in order:
        for child in children[node]:
            if (node, child) not in back and row[child] < row[node] + 1:
                row[child], before[child] = row[node] + 1, node
    # The longest way into the last node forms the middle column.
    spine, node = [], max(order, key=lambda n: row[n])
    while node:
        spine.append(node)
        node = before.get(node, "")
    places = {n: (0.0, -float(row[n])) for n in spine}
    taken: dict[int, int] = {}
    for node in order:
        if node not in places:
            taken[row[node]] = taken.get(row[node], 0) + 1
            side = -1 if taken[row[node]] % 2 else 1  # left first, then right
            places[node] = (side * ((taken[row[node]] + 1) // 2) * 3.8, -float(row[node]))
    return places, back


def _edge_routes(
    graph: Any, places: dict[str, tuple[float, float]], back: set[tuple[str, str]], size: tuple
) -> list[tuple[Any, list[tuple[float, float]]]]:
    """Lay each edge as a line of straight pieces that runs around the boxes.

    An edge to the next row goes straight down. An edge to another column turns once. An
    edge back up runs in a lane left of the boxes, a jump over rows in a lane right of them.
    Edges that meet at the same side of a box meet it at different heights, and an edge that
    goes up meets it higher than one that goes down, so that no two edges cross there.
    """
    half_w, half_h = size[0] / 2, size[1] / 2
    used: dict[float, int] = {}

    def lane(source: str, target: str, side: int) -> float:
        low, high = sorted((places[source][1], places[target][1]))
        spanned = [x for x, y in places.values() if low <= y <= high]
        edge = max(spanned) + half_w if side > 0 else min(spanned) - half_w
        used[edge] = used.get(edge, 0) + 1
        return edge + side * 0.3 * used[edge]

    plans = []
    for edge in sorted(graph.edges, key=lambda e: abs(places[e.source][1] - places[e.target][1])):
        (x1, y1), (x2, y2) = places[edge.source], places[edge.target]
        if (edge.source, edge.target) in back:  # up, in a lane on the left
            plans.append((edge, "lane", "left", "left", lane(edge.source, edge.target, -1)))
        elif x1 == x2 and y1 - y2 > 1.5:  # a jump down over rows, in a lane on the right
            plans.append((edge, "lane", "right", "right", lane(edge.source, edge.target, 1)))
        elif x1 == x2:  # to the next row
            plans.append((edge, "down", "bottom", "top", None))
        elif abs(x1) <= abs(x2):  # from the middle out: sideways, then down
            plans.append((edge, "out", "left" if x2 < x1 else "right", "top", None))
        else:  # from a side back to the middle: down, then sideways
            plans.append((edge, "in", "bottom", "right" if x1 > x2 else "left", None))
    # Where several edges meet one side of a box, spread them over its height.
    meets: dict[tuple[str, str], list[tuple[tuple, int, int]]] = {}
    for number, (edge, _, out_side, in_side, x) in enumerate(plans):
        for end, node, side, other in (
            (0, edge.source, out_side, edge.target),
            (1, edge.target, in_side, edge.source),
        ):
            if side in ("left", "right"):
                up = places[other][1] > places[node][1]
                reach = abs(x - places[node][0]) if x is not None else 0.0
                meets.setdefault((node, side), []).append(((up, reach), number, end))
    shift: dict[tuple[int, int], float] = {}
    for entries in meets.values():
        entries.sort()
        for i, (_, number, end) in enumerate(entries):
            shift[number, end] = 0.0 if len(entries) == 1 else -0.12 + 0.24 * i / (len(entries) - 1)
    routes = []
    for number, (edge, kind, out_side, in_side, x) in enumerate(plans):
        (x1, y1), (x2, y2) = places[edge.source], places[edge.target]
        ys, yt = y1 + shift.get((number, 0), 0.0), y2 + shift.get((number, 1), 0.0)
        if kind == "lane":
            sign = -1 if out_side == "left" else 1
            points = [(x1 + sign * half_w, ys), (x, ys), (x, yt), (x2 + sign * half_w, yt)]
        elif kind == "down":
            points = [(x1, y1 - half_h), (x2, y2 + half_h)]
        elif kind == "out":
            sign = -1 if out_side == "left" else 1
            points = [(x1 + sign * half_w, ys), (x2, ys), (x2, y2 + half_h)]
        else:
            sign = -1 if in_side == "left" else 1
            points = [(x1, y1 - half_h), (x1, yt), (x2 + sign * half_w, yt)]
        routes.append((edge, points))
    return routes


def plot_graph(graph: Any, path: Sequence[str] = (), title: str = "") -> None:
    """Draw the graph of a LangChain chain or agent and mark the way of one run.

    ``get_graph()`` of a chain or an agent returns its nodes and edges. Here they are drawn
    from top to bottom, without a web service such as mermaid.ink. A dashed edge is taken
    only under a condition, for example only when the model asked for a tool. An edge that
    leads back up closes the loop of the agent.

    Args:
        graph: The result of ``get_graph()``.
        path: The names of the nodes in the order a run passed them, for example
            ``run.path`` of an agent run. Their boxes and edges are drawn navy, a node
            passed more than once with the number of passes.
        title: The line above the drawing.
    """
    import matplotlib.pyplot as plt  # imported here, because only the notebooks draw charts
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    places, back = _graph_layout(graph)
    names = {node: graph.nodes[node].name for node in places}
    passes = {name: list(path).count(name) for name in set(path)}
    walked = set(zip(path, path[1:], strict=False))
    width, height = 3.0, 0.56
    routes = _edge_routes(graph, places, back, (width, height))
    xs = [x for _, points in routes for x, _ in points] + [x for x, _ in places.values()]
    rows = -min(y for _, y in places.values())
    low, high = min(xs) - width / 2 - 0.2, max(xs) + width / 2 + 0.2
    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(0.9 * (high - low) + 0.4, 0.8 * (rows + 1) + 0.7))
        for edge, points in routes:
            on_path = (names[edge.source], names[edge.target]) in walked
            colour, line = (NAVY, 2.0) if on_path else (GREY, 1.0)
            style = "--" if edge.conditional else "-"
            layer = 3 if on_path else 2
            if len(points) > 2:
                xs_, ys_ = zip(*points[:-1], strict=True)
                ax.plot(xs_, ys_, color=colour, linewidth=line, linestyle=style, zorder=layer)
            ax.add_patch(
                FancyArrowPatch(
                    points[-2],
                    points[-1],
                    arrowstyle="-|>",
                    mutation_scale=11,
                    color=colour,
                    linewidth=line,
                    linestyle=style,
                    zorder=layer,
                    shrinkA=0,
                    shrinkB=0,
                )
            )
        for node, (x, y) in places.items():
            name = names[node]
            label, block = GRAPH_LABELS.get(name, (name, ""))
            visited = name in passes
            ax.add_patch(
                FancyBboxPatch(
                    (x - width / 2, y - height / 2),
                    width,
                    height,
                    boxstyle="round,pad=0,rounding_size=0.12",
                    facecolor=NAVY if visited else "white",
                    edgecolor=NAVY if visited else GREY,
                    linewidth=1.2,
                    zorder=4,
                )
            )
            ink, faint = ("white", "#C9D3E3") if visited else ("#333333", "#6B7280")
            lines = [(label, 9.5, ink, 0.08 if block else 0.0)]
            if block:
                lines.append((block, 7.5, faint, -0.15))
            for text, size, colour, shift in lines:
                ax.text(
                    x,
                    y + shift,
                    text,
                    ha="center",
                    va="center",
                    fontsize=size,
                    color=colour,
                    zorder=5,
                )
            if passes.get(name, 0) > 1:  # the number of passes on the corner of the box
                ax.text(
                    x + width / 2,
                    y + height / 2,
                    f"{passes[name]}×",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=NAVY,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": NAVY},
                    zorder=6,
                )
        ax.set_xlim(low, high)
        ax.set_ylim(-rows - 0.5, 0.5)
        ax.set_aspect("equal")
        ax.axis("off")
        if title:
            ax.set_title(title, loc="left", fontsize=11, color="#333333")
        # The legend names only the kinds of line that the drawing shows.
        legend = []
        if path:
            legend.append(plt.Line2D([0], [0], color=NAVY, linewidth=2.0, label="Weg dieses Laufs"))
        if any(edge.conditional for edge in graph.edges):
            legend.append(
                plt.Line2D(
                    [0],
                    [0],
                    color=GREY,
                    linewidth=1.0,
                    linestyle="--",
                    label="nur unter einer Bedingung",
                )
            )
        if legend:
            fig.legend(handles=legend, loc="lower center", ncol=len(legend), fontsize=9)
        fig.tight_layout(rect=(0, 0.05 if legend else 0, 1, 1))
        plt.show()
