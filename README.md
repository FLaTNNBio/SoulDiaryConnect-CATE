# SoulDiaryConnect-CATE

Code, data and results of the bachelor's thesis *From Patient Diaries to Emotional Dynamics: Learning Causal
Relationships from Longitudinal Data* (Alessio Del Sorbo, supervisor Prof. Rocco Zaccagnino, BSc in Computer Science,
University of Salerno, academic year 2025-2026), developed in the context of
[SoulDiaryConnect](https://github.com/FLaTNNBio/SoulDiaryConnect2.0).

The thesis asks whether what can be extracted from a patient's diary is enough to recommend to the therapist, every
week, the technique that will help them most. To answer, it builds an evaluation environment with known ground truth:

- a simulator generates virtual patients and their response to each technique;
- a generator LLM writes the diaries of 48 of these patients, and an extractor LLM reads them blind;
- an extraction-error model reproduces the errors measured on these diaries in thousands of simulated patients, in
  three extraction-quality scenarios (ideal, realistic, unfavourable);
- nine CATE estimators learn from datasets of patients already treated, and their recommendations are compared with the
  best technique, which in the simulated world is always known.

The thesis, the code and the data are in Italian.

## Contents

```text
codice/           the Python code (package codice)
dati/
├── taratura/     strength of the techniques in the two worlds
├── istruzioni/   the instructions given to the two LLMs, word for word
└── diari/        the 48 synthetic diaries: generation traces, texts, extraction batches and readings
risultati/        the results reported in the thesis
requirements.txt
```

## Reproducing the results

You need Python 3.12 and the libraries in `requirements.txt` (`pip install -r requirements.txt`). On macOS, LightGBM
also needs the OpenMP library, `libomp`. Run every command from the repository root.

| Command | What it does | Output |
|---|---|---|
| `python -m codice.diari prepara` | regenerates the ground truth of the 48 diaries and the map of the reading codes, and checks that generation traces and extraction batches are identical to the saved ones | `dati/diari/.privato/` |
| `python -m codice.diari controlla` | the automatic checks on texts and readings | |
| `python -m codice.diari valuta` | coverage and accuracy of the extraction, by style, technique and patient | `risultati/qualita_estrazione.json` |
| `python -m codice.modello_errore stima` | the two error profiles (standard and unfavourable) | `risultati/modello_errore.json` |
| `python -m codice.modello_errore valida` | validation of the error model on the same 48 patients | `risultati/validazione_modello_errore.json` |
| `python -m codice.esperimenti curva SCENARIO MONDO` | one learning curve: N from 100 to 2,000 patients, 10 replicates, two datasets, nine estimators | `risultati/curve/` |
| `python -m codice.esperimenti riassunto` | measures, number of patients needed to meet the thresholds, best estimator, cost of the extraction error | `risultati/riassunto.txt` |
| `python -m codice.esperimenti analisi` | analysis of the datasets: positivity, balance, attenuation of the outcome | `risultati/analisi_dataset_principale.txt` |
| `python -m codice.esperimenti appaiamento` | quick check: the three scenarios have the same patients and the same techniques | |
| `python -m codice.capitolo7` | the numbers of Chapter 7, with the four estimators reported in the thesis | `risultati/capitolo7.txt` |
| `python -m codice.taratura` | recomputes the strength of the techniques (not needed to reproduce the results) | `dati/taratura/` |

- `SCENARIO` is the extraction scenario: `ideale`, `realistica` or `sfavorevole` (ideal, realistic, unfavourable).
- `MONDO` is the world: `principale` (main) or `controllo` (control).
- `diari controlla`, `diari valuta`, `modello_errore stima` and `modello_errore valida` need `diari prepara` first.
- Preparing the world of a curve takes a few minutes. After that, each replicate takes from a few seconds (100
  patients) to about twenty seconds (2,000 patients).
- All computations use fixed seeds.

## Where each part of the thesis is

| In the thesis | In the code |
|---|---|
| Simulator: patients, states, events, exercises, simulated therapist | `codice/simulatore.py` |
| The two worlds and the calibration of the techniques | `codice/mondi.py`, `codice/taratura.py` |
| Writing the diaries and blind extraction | `codice/diari.py`, `dati/istruzioni/`, `dati/diari/` |
| The extraction-error model and the three scenarios | `codice/modello_errore.py`, `codice/estrazione.py` |
| Randomized and observational datasets, test cases and true effects | `codice/dataset.py` |
| Estimators, constant policy and oracle | `codice/stimatori.py` |
| Measures and thresholds | `codice/misure.py`, `codice/esperimenti.py` |
| Results | `codice/esperimenti.py`, `codice/capitolo7.py`, `risultati/` |

## The diary files

The files in `dati/diari/` and `dati/istruzioni/` are exactly those written and read by the two LLMs, unchanged. The
models used are listed in `dati/diari/MODELLI.md`. The files use the words of the instructions, which correspond to the
terms of the thesis as follows:

| In the files | In the thesis |
|---|---|
| scheda | traccia di generazione (generation trace) |
| lettura | estrazione (extraction) |
| modo di scrivere aperto, cronachista, laconico | stile espressivo, fattuale, essenziale (expressive, factual, essential style) |
| fatto brutto rimediabile / non rimediabile (`brutto`, `cambiabile`) | evento negativo risolvibile / non risolvibile (solvable / unsolvable negative event) |
| fatto bello (`bello`) | evento positivo (positive event) |
| ritiro (`ritirata`) | giornata di ritiro sociale (day of social withdrawal) |
| esercizio respiro, problema, attività | slow breathing, problem solving, behavioural activation exercise |
| U, E, T, C | mood, energy, tension, sense of control |

- The instructions mention the paths and commands of the working folder used at the time.
- The diaries are synthetic: no real diary was given to the LLMs, and none is published here.
- The ground truth of each day is not published. `python -m codice.diari prepara` regenerates it from the simulator in
  `dati/diari/.privato/`.
