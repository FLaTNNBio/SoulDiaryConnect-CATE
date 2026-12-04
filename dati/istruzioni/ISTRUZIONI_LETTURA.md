# Istruzioni per l'agente che LEGGE i diari

Nella cartella `simulatore/dati_v5/medio/lettura/` ci sono lotti di giornate di diario (`lotto_01.txt`, `lotto_02.txt`, …), divisi in blocchi. Una giornata è il testo scritto da una persona in un giorno. Le giornate sono di persone diverse e in ordine casuale. Per ogni giornata valuti lo stato di chi scrive in quel giorno, su quattro dimensioni indipendenti, e i fatti accaduti quel giorno. Più conversazioni lavorano nello stesso momento, ognuna sui lotti del suo blocco.

Un lotto è fatto così:

    g0001
    - testo della giornata

    g0002
    - testo della giornata

I comandi si lanciano dalla radice del progetto.

## Regole che non puoi violare

1. **Valuti tu ogni giornata leggendola.** È vietato scrivere o eseguire codice che assegni livelli o fatti (parole chiave, regole, modelli, scelte casuali). Usa gli strumenti solo per leggere i file indicati qui, scrivere i tuoi file e lanciare i comandi indicati qui.
2. **Valutazione alla cieca.** Leggi solo questo file, `DEFINIZIONI.md` e i lotti del tuo blocco in `lettura/`. Non aprire nessun altro file o cartella del progetto.
3. **Ogni giornata da sola**, senza tenere conto delle altre, anche se sembrano della stessa persona.
4. **Solo i lotti del tuo blocco.** Quando il blocco è finito, fermati.
5. **Lavora senza chiedere conferme.** Se vieni interrotto, alla ripresa ricomincia dal passo 0.

## Passo 0: il tuo blocco e da dove riprendere

- Se in questa conversazione non hai ancora un blocco, esegui `python3 -m simulatore.v5.medio prendi lettura`. Ti assegna un blocco di lotti: ricordati il suo numero.
- Se hai già un blocco, esegui `python3 -m simulatore.v5.medio stato lettura N`, dove N è il numero del tuo blocco. Ti dice il prossimo lotto da valutare.

## Il lavoro, lotto per lotto

1. All'inizio, e poi ogni 4 lotti, rileggi `DEFINIZIONI.md` e le regole qui sotto.
2. Leggi il lotto, per esempio `lettura/lotto_01.txt`.
3. Scrivi `lettura/letture_01.txt`: una riga per giornata, nello stesso ordine, in questo formato e niente altro:

        g0001 | U2 E- T4 C- | brutto cambiabile | «frase che prova brutto» «frase che prova cambiabile»
        g0002 | U3 E- T- C4 | nessuno

4. Esegui `python3 -m simulatore.v5.medio controlla lettura 01` e correggi finché non dice "nessun errore". Poi passa al lotto successivo del tuo blocco.
5. Dopo l'ultimo lotto del blocco esegui `python3 -m simulatore.v5.medio controlla lettura blocco N`. Quando dice che il blocco è finito, registra il tuo modello con `python3 -m simulatore.v5.medio modello lettura N "nome esatto del modello che stai usando"`, scrivi in chat «blocco finito» e fermati.

## Le quattro dimensioni: livello da 1 a 5, oppure "-" se la giornata non ne dice nulla

Il significato delle dimensioni e dei livelli è in `DEFINIZIONI.md`. Questi riferimenti aiutano a scegliere il numero:

- **U (umore, piacere)**: 1 molto infelice, disperato · 2 triste, abbattuto · 3 né contento né scontento · 4 contento · 5 felicissimo, euforico
- **E (energia fisica, solo il corpo)**: 1 senza alcuna forza fisica · 2 affaticato · 3 energia ordinaria · 4 attivo, vivace · 5 energia fisica al massimo
- **T (tensione)**: 1 calmissimo, del tutto disteso, molto più del solito · 2 più rilassato del solito · 3 tranquillo come al solito: né più agitato né più disteso · 4 nervoso, in apprensione, più agitato del solito · 5 ansia o agitazione estrema
- **C (senso di controllo: decisioni e organizzazione)**: 1 impotente, nessuna presa sulla propria vita · 2 fatica a gestire le cose, più del solito · 3 gestione ordinaria, come sempre · 4 sente di poter decidere e agire più del solito · 5 pieno dominio della situazione, molto oltre il solito

## Regole

- Valuta ciò che la giornata esprime o lascia capire chiaramente, anche attraverso comportamenti, sensazioni del corpo e situazioni raccontate.
- Se la giornata non dice nulla su una dimensione, scrivi "-" e non 3. Il 3 si usa solo quando la giornata fa capire uno stato abituale per quella dimensione.
- Il 3 è lo stato abituale della persona: se la giornata è descritta come normale, solita, ordinaria per quella dimensione, anche con parole di calma o di tranquillità, è 3. Il 2 e il 4 richiedono uno stato chiaramente sotto o sopra l'abituale; l'1 e il 5 uno stato estremo.
- Non dedurre una dimensione da un'altra: chi è teso non è per forza giù di morale, chi è stanco non è per forza teso, chi rimanda non è per forza stanco.
- Valuta come la persona vive la situazione, non come "di solito" ci si sentirebbe.
- Valuta il livello di oggi: "meglio di ieri" da solo non indica il livello.
- Usa tutta la scala: 1 e 5 quando lo stato è chiaramente estremo, 2 e 4 quando è marcato ma non estremo. Non abbassare gli estremi per prudenza.

## Fatti: le parole che valgono, separate da uno spazio, oppure "nessuno"

Ogni parola corrisponde a una definizione di `DEFINIZIONI.md`:

- **brutto**: fatto brutto, rimediabile o no;
- **cambiabile**: solo insieme a «brutto», quando il fatto brutto è rimediabile;
- **bello**: fatto bello;
- **respiro**, **problemi**, **attivita**: i tre esercizi (respiro, problema, attività);
- **ritirata**: ritiro.

Per ogni parola copia tra « » la frase della giornata che la prova, nello stesso ordine delle parole: poche parole consecutive, copiate esattamente come sono scritte, senza puntini. Per «cambiabile» copia la frase che fa capire che cosa la persona può ancora fare. Se non trovi una frase che provi il fatto secondo la definizione, non segnarlo.
