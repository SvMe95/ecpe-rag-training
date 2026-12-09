# Retrieval-Augmented Generation für Expertenwissen in der Leistungselektronik: Notebooks zu Tag 2

Notebook-Reihe zu Tag 2 der ECPE-Schulung „KI für Produktionsprozesse von Komponenten elektrischer
Antriebssysteme“. Der Theorieteil erklärt, wie Sprachmodelle, RAG und Agenten arbeiten. In den
Notebooks läuft ein kleiner, vollständiger Assistent für technisches Fachwissen Schritt für Schritt
in Google Colab. Die Codezellen sind fertig, eigener Code ist nicht nötig.
Die Daten sind 46 fiktive Dokumente eines Herstellers von Leistungsmodulen, 46 Testfragen mit
Referenzantwort und eine fiktive Produktionsdatenbank.

## Notebooks

| Nr. | Notebook | Inhalt | Öffnen |
|---|---|---|---|
| W0 | [Der Datensatz](notebooks/00_dataset.ipynb) | Dokumentliste, ein 8D-Bericht als Seite und als Text, Revisionen, Länge der Dokumente in Tokens, Fragetypen des Testsets | [Colab](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/00_dataset.ipynb) |
| W1 | [Grundlagen Sprachmodell](notebooks/01_llm_basics.ipynb) | Tokens und Latenz, Temperatur, Structured Output, Antworten ohne Dokumente, Regeln im Prompt | [Colab](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/01_llm_basics.ipynb) |
| W2 | [Eine erste RAG-Pipeline](notebooks/02_first_rag.ipynb) | Chunking, Embeddings, Retrieval, Antworten mit Quellenangaben, Abstention | [Colab](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/02_first_rag.ipynb) |
| W3 | [Bessere Suche](notebooks/03_better_retrieval.ipynb) | Parsing, Chunking nach Überschriften, Metadatenfilter, Hybrid Search, Reranking, Query Rewriting | [Colab](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/03_better_retrieval.ipynb) |
| W4 | [Bewertung](notebooks/04_evaluation.ipynb) | Testset, Retrieval-Metriken, Baseline und verbesserte Pipeline, Ablation, LLM-as-a-Judge | [Colab](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/04_evaluation.ipynb) |
| W5 | [Agentic RAG](notebooks/05_agentic_rag.ipynb) | Tools, Tool Calls, der Agent als Graph, Trace, Freigabe, Allowlist, Filter gegen Prompt Injection | [Colab](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/05_agentic_rag.ipynb) |
| 06 | [Offene Aufgabe](notebooks/06_open_task.ipynb) | Ein Auftrag der Qualitätsleitung in drei Etappen: Starter-Pipeline ausprobieren, eine eigene Verbesserung mit Gemini umsetzen, beide auf einem Prüfsatz vergleichen, etwa 90 Minuten | [Colab](https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/06_open_task.ipynb) |

Jedes Notebook läuft in einer eigenen Colab-Runtime und beginnt deshalb mit zwei
Einrichtungszellen. Notebook W0 liest nur Dateien des Repositorys und braucht keinen API-Schlüssel.
In Notebook 06 schreiben die Teilnehmenden den Code ihrer Verbesserung mit Gemini, dem
Assistenten in Colab. Die Auswertung auf dem Prüfsatz ist vorbereitet. Zusätzliche Pakete, die Gemini vorschlägt, sind nicht nötig. Ein eigenes `pip install langchain-community` kann in Colab numpy neu installieren und die Sitzung stören. Gemini ist mit einem privaten Google-Konto kostenlos, fehlt aber bei manchen
Firmen- und Workspace-Konten, für Konten unter 18 Jahren und in einigen Ländern.
Alle Notebooks sind mit den Modellen der Schulung ausgeführt und mit ihren Ausgaben gespeichert,
sodass sich jedes Ergebnis auch ohne Start lesen lässt. Eine ausgeführte Zelle zeigt danach die
Ausgabe des eigenen Laufs.

## Weg A: Google Colab, ohne Installation

1. Ein Notebook in der Tabelle über *Colab* öffnen, zum Beispiel W1, und mit einem Google-Konto
   anmelden.
2. Den Kursschlüssel als Secret speichern. Dazu das Schlüsselsymbol am linken Rand von Colab
   (*Secrets*) anklicken, *Add new secret* wählen, als Name `LLM_API_KEY` und als Wert den
   Kursschlüssel eintragen und *Notebook access* einschalten. Das Secret gehört zum Google-Konto
   und gilt damit für alle Notebooks. Fragt ein anderes Notebook nach dem Zugriff, *Grant access*
   wählen.
3. Die Zellen der Reihe nach mit Umschalt+Enter ausführen, zuerst die beiden Einrichtungszellen.
   Den Hinweis auf die Herkunft von GitHub mit *Run anyway* bestätigen. Die erste Zelle holt den
   Kurscode und installiert die Pakete. Die zweite prüft den Schlüssel einmalig und kostenfrei beim
   Anbieter und nennt Endpunkt und Modelle, den Schlüssel selbst nicht. Scheitert die Prüfung,
   nennt die letzte Zeile der Meldung die Ursache: ein fehlendes Secret, ein falscher Name oder
   Wert, ein ausgeschalteter Notebook-Zugriff oder bei *No connection* das Netzwerk.

Die Kursleitung gibt den Kursschlüssel im Raum aus und schaltet ihn nach der Schulung ab. Er gehört
in keine Zelle und in kein Notebook. Ohne Schlüssel endet die zweite Einrichtungszelle mit einer
Meldung, und nur Notebook W0 läuft. Die gespeicherten Ausgaben der Notebooks zeigen dann alle
Ergebnisse zum Lesen.

Colab und die Modell-API sind öffentliche Cloud-Dienste. Deshalb nur die fiktiven Dokumente dieses
Repositorys oder öffentliche Dokumente verwenden und nichts Vertrauliches aus dem eigenen
Unternehmen.

## Weg B: eigener Rechner

Voraussetzung ist Python 3.12 oder neuer und [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/SvMe95/ecpe-rag-training.git
cd ecpe-rag-training
uv sync
uv run jupyter lab
```

`course.env` enthält Endpunkt und Modellnamen der Schulung, keinen Schlüssel. Für den eigenen
Schlüssel oder einen anderen Endpunkt `.env.example` nach `.env` kopieren. Jeder OpenAI-kompatible
Endpunkt für Chat Completions funktioniert, auch ein Gateway im Unternehmen oder ein eigener
Inferenzserver wie vLLM oder der llama.cpp-Server. Vier Einstellungen in `.env` wählen den
Modelldienst: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` und `EMBEDDING_MODEL`. Der Code bleibt
derselbe. `docs/participant_setup.md` beschreibt die Einrichtung ausführlich.

## Ordner

| Ordner | Inhalt |
|---|---|
| `notebooks` | Notebook W0 zum Datensatz, die Walkthroughs W1 bis W5 und Notebook 06 mit der offenen Aufgabe, mit den Ausgaben des Referenzlaufs |
| `src/pe_rag` | Python-Paket auf Basis von LangChain, mit einem lesbaren Modul je Schritt der Pipeline |
| `data` | fiktive Dokumente, Testset und Produktionsdaten |
| `docs` | Einrichtung, Code-Tour, Glossar, Cheat Sheet und die verwendeten Werkzeuge, auf Englisch |
| `tests` | Unit-Tests, darunter ein Mock-Endpunkt, der die API ersetzt |
| `qa` | Ergebnisse des Referenzlaufs |

`docs/code_tour.md` nennt zu jedem Schritt der Walkthroughs die Funktion, die das Ergebnis erzeugt.

## Daten

`data/corpus/` enthält 46 fiktive Dokumente eines Herstellers von Leistungsmodulen, 33 als PDF,
6 als Word-Datei und 7 als Markdown, mit der Liste `manifest.csv`. `data/eval/testset.csv` enthält
46 Testfragen in sechs Typen mit Referenzantwort und den Dokumenten, die sie beantworten. Sechs
davon beantwortet kein Dokument. `data/eval/judge_validation.csv` enthält zwölf benotete Antworten
für die Validierung des LLM-as-a-Judge. `data/eval/checkset.csv` enthält die zehn Fragen des
Prüfsatzes von Notebook 06, je zwei pro Fragetyp, die im Testset nicht vorkommen. `data/production.sqlite` enthält Produkte, Anlagen, Lose,
Prüfergebnisse und Abweichungen für die Tools des Agenten. Dokumente und Fragen sind auf Englisch.
Notebook W0 zeigt Dokumentliste, Dokumenttypen, Revisionen und Testfragen im Überblick.

Hersteller, Produkte, Lose, Dokumente und Messwerte sind für die Schulung erfunden. Die Werte sind
realistisch, aber nicht für technische Entscheidungen bestimmt.

## Ergebnisse

Referenzlauf von Notebook W4 mit dem Embedding-Modell text-embedding-3-small, gemessen an den 40
beantwortbaren Testfragen und den ersten fünf Treffern (`qa/eval_results.csv`):

| Metrik | Baseline | Verbesserte Pipeline |
|---|---|---|
| Recall@5 | 0,925 | 0,988 |
| Hit Rate@5 | 0,975 | 1,000 |
| MRR | 0,798 | 0,942 |
| nDCG@5 | 0,800 | 0,940 |
| Revision Check (niedriger ist besser) | 0,175 | 0,000 |
| Wert im Kontext | 15 von 26 | 26 von 26 |

Die Baseline liest die Dokumente mit dem einfachen Parser, zerlegt sie per Fixed-Size Chunking in
Chunks zu 800 Zeichen und nutzt nur Semantic Search. Die verbesserte Pipeline liest Tabellen mit dem
Tabellen-Parser, schneidet entlang der Überschriften mit Kontext-Kopfzeile, filtert nach Produkt und
Revision, kombiniert Keyword Search und Semantic Search und ordnet die Treffer mit einem Reranker
neu. Der Revision Check ist der Anteil der Fragen, bei denen eine andere Revision vor der richtigen
steht. Wert im Kontext zählt bei den 26 Fragen, deren Referenzantwort mit einem Wert beginnt, wie
oft dieser Wert mit Einheit in einer der fünf Textstellen eines relevanten Dokuments steht. Das
Sprachmodell geht in diese Metriken nicht ein, deshalb ergibt ein eigener Lauf in der Regel dieselben
Werte. Notebook W4 stellt ihn neben den Referenzlauf.

## Nach der Schulung

Die Notebooks laufen weiter in Colab mit einem eigenen Schlüssel als Secret `LLM_API_KEY` oder auf
dem eigenen Rechner (Weg B). Der Abschnitt „Weiterführend“ am Ende jedes Walkthroughs nennt nächste
Schritte für einen eigenen Anwendungsfall.
