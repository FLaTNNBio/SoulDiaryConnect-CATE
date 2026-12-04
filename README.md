# SoulDiaryConnect-CATE

Un ambiente di valutazione a verità nota per capire se ciò che si ricava dal diario di un paziente basta a
raccomandare al terapeuta, ogni settimana, la tecnica che lo aiuterà di più. Il progetto nasce nel contesto di
[SoulDiaryConnect](https://github.com/FLaTNNBio/SoulDiaryConnect2.0).

Come funziona:

- un simulatore genera pazienti virtuali e la loro risposta a ogni tecnica;
- un LLM generatore scrive i diari di 48 di questi pazienti e un LLM estrattore li legge alla cieca;
- un modello dell'errore di estrazione riproduce gli errori misurati su questi diari in migliaia di pazienti simulati,
  in tre scenari di qualità dell'estrazione (ideale, realistica, sfavorevole);
- nove stimatori del CATE imparano da dataset di pazienti già seguiti, e le loro raccomandazioni si confrontano con la
  tecnica migliore, che nel mondo simulato è sempre nota.

## Contenuto

```text
codice/           il codice Python (pacchetto codice)
dati/
├── taratura/     forze delle tecniche nei due mondi
├── istruzioni/   le istruzioni date ai due LLM, parola per parola
└── diari/        i 48 diari sintetici: tracce di generazione, testi, lotti di estrazione e letture
risultati/        i risultati
requirements.txt
```

## Rifare i risultati

Serve Python 3.12 con le librerie di `requirements.txt` (`pip install -r requirements.txt`). Su macOS LightGBM richiede
anche la libreria OpenMP, `libomp`. I comandi si lanciano dalla radice del repository.

| Comando | Che cosa fa | Risultato |
|---|---|---|
| `python -m codice.diari prepara` | rigenera la verità dei 48 diari e la mappa dei codici di lettura, e controlla che tracce di generazione e lotti di estrazione siano identici a quelli salvati | `dati/diari/.privato/` |
| `python -m codice.diari controlla` | i controlli automatici sui testi e sulle letture | |
| `python -m codice.diari valuta` | copertura e accuratezza dell'estrazione, per stile, per tecnica e per paziente | `risultati/qualita_estrazione.json` |
| `python -m codice.modello_errore stima` | i due profili d'errore (standard e sfavorevole) | `risultati/modello_errore.json` |
| `python -m codice.modello_errore valida` | la validazione del modello dell'errore sugli stessi 48 pazienti | `risultati/validazione_modello_errore.json` |
| `python -m codice.esperimenti curva SCENARIO MONDO` | una curva di apprendimento: N da 100 a 2.000 pazienti, 10 repliche, due dataset, nove stimatori | `risultati/curve/` |
| `python -m codice.esperimenti riassunto` | misure, numero di pazienti che supera le soglie, stimatore migliore, costo dell'errore di estrazione | `risultati/riassunto.txt` |
| `python -m codice.esperimenti analisi` | analisi dei dataset: positività, bilanciamento, attenuazione dell'esito | `risultati/analisi_dataset_principale.txt` |
| `python -m codice.esperimenti appaiamento` | controllo veloce: i tre scenari hanno gli stessi pazienti e le stesse tecniche | |
| `python -m codice.capitolo7` | le tabelle finali dei risultati, con i quattro stimatori principali | `risultati/capitolo7.txt` |
| `python -m codice.taratura` | ricalcola le forze delle tecniche (non serve per rifare i risultati) | `dati/taratura/` |

- `SCENARIO` è `ideale`, `realistica` o `sfavorevole`; `MONDO` è `principale` o `controllo`.
- I comandi `diari controlla`, `diari valuta`, `modello_errore stima` e `modello_errore valida` richiedono prima
  `diari prepara`.
- Preparare il mondo di una curva richiede qualche minuto. Poi ogni replica richiede da pochi secondi (100 pazienti) a
  una ventina di secondi (2.000 pazienti).
- Tutti i calcoli usano semi fissi.

## Dove si trova ogni parte

| Parte | File |
|---|---|
| Simulatore: pazienti, stati, eventi, esercizi, terapeuta simulato | `codice/simulatore.py` |
| I due mondi e la taratura delle tecniche | `codice/mondi.py`, `codice/taratura.py` |
| La scrittura dei diari e l'estrazione alla cieca | `codice/diari.py`, `dati/istruzioni/`, `dati/diari/` |
| Il modello dell'errore e i tre scenari | `codice/modello_errore.py`, `codice/estrazione.py` |
| Dataset randomizzato e osservazionale, casi di prova ed effetti veri | `codice/dataset.py` |
| Stimatori, politica costante e oracolo | `codice/stimatori.py` |
| Misure e soglie | `codice/misure.py`, `codice/esperimenti.py` |
| Risultati | `codice/esperimenti.py`, `codice/capitolo7.py`, `risultati/` |

## I file dei diari

I file in `dati/diari/` e `dati/istruzioni/` sono quelli scritti e letti dai due LLM, senza modifiche. I modelli usati
sono indicati in `dati/diari/MODELLI.md`. I file usano le parole delle istruzioni, che corrispondono a questi termini:

| Nei file | Termine corrispondente |
|---|---|
| scheda | traccia di generazione |
| lettura | estrazione |
| modo di scrivere aperto, cronachista, laconico | stile espressivo, fattuale, essenziale |
| fatto brutto rimediabile / non rimediabile (`brutto`, `cambiabile`) | evento negativo risolvibile / non risolvibile |
| fatto bello (`bello`) | evento positivo |
| ritiro (`ritirata`) | giornata di ritiro sociale |
| esercizio respiro, problema, attività | esercizio di respirazione lenta, problem solving, attivazione comportamentale |
| U, E, T, C | umore, energia, tensione, senso di controllo |

- Le istruzioni citano i percorsi e i comandi della cartella di lavoro di allora.
- I diari sono sintetici: nessun diario reale è stato dato agli LLM o è pubblicato qui.
- La verità di ogni giornata non è pubblicata: `python -m codice.diari prepara` la rigenera dal simulatore in
  `dati/diari/.privato/`.
