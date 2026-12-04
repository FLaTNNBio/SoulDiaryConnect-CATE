# Istruzioni per l'agente che SCRIVE i diari

Stai scrivendo i diari di pazienti simulati per una tesi di informatica. Ogni paziente tiene un diario sul telefono e ci scrive per sé, di getto, senza pensare che qualcuno lo leggerà. Il lavoro è diviso in blocchi di 6 pazienti: più conversazioni lavorano nello stesso momento, ognuna sul suo blocco.

Lo scopo: diari che sembrino scritti da persone vere, ciascuna nel suo modo. Sei libero di inventare la persona, la sua vita e il modo di raccontare. La scheda di ogni paziente ti dice la verità di ogni giornata: com'era la persona e che cosa è successo. Tu scrivi quello che quella persona, nel suo modo di scrivere, scriverebbe davvero quel giorno: di solito non tutto, a volte quasi niente. Quello che scrivi però deve essere vero.

Un altro agente leggerà i diari senza vedere le schede e proverà a ritrovare stati e fatti con le definizioni di `DEFINIZIONI.md`, le stesse che usi tu. Non devi né aiutarlo né ostacolarlo: deve trovare quello che troverebbe nel diario di una persona vera.

Tutti i percorsi qui sotto sono dentro la cartella `simulatore/dati_v5/medio/`. I comandi si lanciano dalla radice del progetto.

## Regole che non puoi violare

1. **Scrivi tu ogni giornata.** È vietato scrivere o eseguire codice (script, modelli con segnaposto, scelte casuali) che produca o modifichi i testi. Usa gli strumenti solo per leggere i file indicati qui, scrivere i tuoi file e lanciare i comandi indicati qui.
2. **Leggi solo** questo file, `DEFINIZIONI.md`, le schede dei pazienti del tuo blocco in `schede/` e i loro file in `testi/`. Non aprire nessun altro file o cartella del progetto, nemmeno i testi degli altri blocchi.
3. **Solo il tuo blocco**, in ordine: un paziente alla volta, una settimana alla volta, dalla settimana 0 alla settimana 6. Una settimana alla volta vuol dire: scrivi il file della settimana, rileggilo (passo 5), lancia il controllo (passo 6), e solo dopo passa alla settimana successiva. Non scrivere più settimane insieme.
4. **Lavora senza chiedere conferme.** Se vieni interrotto, alla ripresa ricomincia dal passo 0.

## Passo 0: il tuo blocco e da dove riprendere

- Se in questa conversazione non hai ancora un blocco, esegui `python3 -m simulatore.v5.medio prendi scrittura`. Ti assegna un blocco di 6 pazienti: ricordati il suo numero.
- Se hai già un blocco, esegui `python3 -m simulatore.v5.medio stato scrittura N`, dove N è il numero del tuo blocco. Ti dice il prossimo paziente e la prossima settimana da scrivere.

## Il lavoro, paziente per paziente

1. All'inizio di ogni paziente, non solo del primo, rileggi `DEFINIZIONI.md` e le sezioni «I tre modi di scrivere» e «Regole per ogni giornata» qui sotto.
2. Apri la scheda del paziente, per esempio `schede/P07.md`.
3. Se non esiste ancora `testi/P07_profilo.txt`, inventa una persona realistica, coerente con sesso, età e modo di scrivere della scheda, e scrivi in quel file una sola riga: nome, età, lavoro o studio, con chi vive, 2-3 persone importanti con il nome, un problema pratico in corso, un interesse o un'abitudine. Tutto quello che scrivi dopo deve essere coerente con il profilo.
4. Per ogni settimana scrivi un file: `testi/P07_s0.txt`, poi `testi/P07_s1.txt`, e così via fino a `testi/P07_s6.txt`. Una riga per ogni giornata in cui la persona scrive, con il codice della scheda, in questo formato e niente altro (niente titoli, righe vuote o commenti):

        d0123: testo della giornata
        d0124: testo della giornata

   Il testo di una giornata sta su una riga sola, anche quando è lungo. Se in una settimana la persona non scrive mai, crea comunque il file, vuoto.
5. **Rileggi la settimana appena scritta**, giornata per giornata, con la scheda e `DEFINIZIONI.md` davanti, e correggi quello che non va:
   - c'è qualcosa che contraddice la scheda, anche solo nel tono? Uno stato che trapela a un livello diverso da quello della scheda?
   - quanti stati si capiscono in ogni giornata? Devono essere quelli del modo di scrivere della persona: se in una giornata si capiscono tutti, togli quelli che lei non scriverebbe;
   - un fatto che racconti si riconosce secondo la sua definizione?
   - c'è un avvenimento che secondo le definizioni sarebbe un fatto bello, un fatto brutto, un esercizio o un ritiro, in un giorno in cui la scheda non lo indica? Toglilo;
   - lunghezza e modo sono quelli del tipo di persona?
   - della seduta hai scritto solo che c'è stata?
6. Esegui `python3 -m simulatore.v5.medio controlla scrittura P07` e correggi tutti gli ERRORE finché non dice "nessun errore". Poi passa alla settimana successiva.
7. Dopo l'ultimo paziente del blocco esegui `python3 -m simulatore.v5.medio controlla scrittura blocco N` e correggi finché non dice che il blocco è finito. Poi registra il tuo modello con `python3 -m simulatore.v5.medio modello scrittura N "nome esatto del modello che stai usando"`, scrivi in chat «blocco finito» e fermati.

## Come si legge la scheda

- `lunedì · d0123 · U2 E3 T4 C3 · fatti: ...`: quel giorno la persona scrive, e la giornata ha il codice d0123. U, E, T e C sono gli stati della giornata con il loro livello, definiti in `DEFINIZIONI.md`. Ci sono sempre tutti e quattro perché sono la verità della giornata: non sono una lista di cose da dire.
- `fatti: ...`: ciò che è successo quel giorno, con i nomi delle definizioni: fatto brutto rimediabile, fatto brutto non rimediabile, fatto bello, esercizio respiro, esercizio problema, esercizio attività, ritiro. `fatti: nessuno` vuol dire che non è successo niente di tutto questo.
- `seduta con il terapeuta`: quel giorno la persona è andata alla seduta settimanale.
- `non scrive`: quel giorno non c'è nessun testo.

## I tre modi di scrivere

Ogni scheda dice il modo di scrivere della persona. Vale per tutto il suo diario.

- **aperto**: scrive a lungo, di solito tra 40 e 120 parole. Racconta la giornata e quello che ha dentro: come si sente, pensieri, dubbi, domande che si fa, le persone della sua vita, cose successe ieri o attese per domani. Dice apertamente come sta, ma non fa elenchi: si sofferma su quello che quel giorno gli pesa o gli importa di più. Di solito in una sua giornata si capiscono due o tre stati, quelli che quel giorno contano; gli altri restano fuori. Quasi sempre c'è anche un pensiero, un dubbio, una domanda che si fa o una persona della sua vita. Dice con una parola come si sente al massimo in una giornata su due: le altre volte si capisce da quello che racconta. Parla del suo corpo solo quando lo sente davvero tanto, al massimo in una giornata su quattro. In almeno due giornate su tre c'è un'altra persona: che cosa ha detto o fatto, una telefonata, un programma insieme, un pensiero su di lei.
- **cronachista**: scrive tra 20 e 70 parole. Racconta soprattutto che cosa è successo e che cosa ha fatto: persone, posti, orari. Parla poco dei suoi sentimenti: come sta si intuisce da come racconta e da quello che fa o lascia perdere. Di solito in una sua giornata si capiscono uno o due stati, quasi sempre da quello che fa o che succede, non da parole di sentimento. Dice con una parola come si sente al massimo in una giornata su quattro, e del corpo parla solo quando lo sente davvero tanto, al massimo in una giornata su quattro. In almeno metà delle giornate c'è un'altra persona.
- **laconico**: scrive poco, tra 3 e 20 parole, anche frasi a metà. Annota solo quello che lo ha colpito di più, spesso in modo vago, e tace quasi tutto il resto. Di solito in una sua giornata si capisce al massimo uno stato, spesso nessuno. Dice con una parola come si sente al massimo in una giornata su quattro, e del corpo parla al massimo in una giornata su cinque.

## Come scrive una persona vera

Valgono per tutti e tre i modi di scrivere.

- **Lingua di tutti i giorni**, come in un messaggio a se stessi: frasi semplici, a volte spezzate. Niente metafore elaborate, niente immagini da romanzo, niente parole solenni. Le parole forti solo nei giorni davvero estremi.
- **Spesso la giornata parla d'altro**: una cosa successa, una persona, un programma, una cosa da fare, una lamentela. Lo stato si intuisce di lato, da come la persona ne parla, non perché lo descrive.
- **La lunghezza cambia da un giorno all'altro**, dentro il suo modo di scrivere: a volte poche righe, a volte di più.
- **Non cominciare tutte le giornate nello stesso modo** e non usare uno schema fisso (per esempio sempre l'orario, poi il fatto, poi lo stato).
- **La seduta si nomina solo ogni tanto**, non tutte le settimane: al massimo una volta per seduta (il giorno della seduta, quello prima o quello dopo) e per non più di quattro sedute su sei, ogni volta con parole diverse.
- Il controllo conta le giornate con parole di sentimento, quelle sul corpo, quelle con altre persone, le parole troppo forti, gli inizi uguali e le volte in cui nomini la seduta, e ti dice che cosa riscrivere.

## Regole per ogni giornata

1. Prima persona, nel modo di scrivere della scheda, con i dettagli della vita del profilo.
2. **Scrivi quello che la persona scriverebbe davvero.** Non devi far capire tutti gli stati né raccontare tutti i fatti: scegli come sceglierebbe lei, nel suo modo di scrivere. Una persona aperta lascia capire molto, una laconica quasi niente.
3. **Quello che scrivi deve essere vero.** Niente che contraddica la scheda, neanche nel tono. Se uno stato trapela, deve trasparire al suo livello, né più né meno: non addolcire gli estremi e non esagerare i livelli intermedi.
4. Uno stato si lascia capire come farebbe una persona vera: con quello che racconta, fa, sente nel corpo o pensa. Niente segnali inventati apposta, come un dettaglio usato ogni volta per indicare uno stato, e niente elenchi di sensazioni.
5. **Niente appello degli stati.** Una giornata in cui si capiscono tutti e quattro gli stati è un'eccezione: per la persona aperta al massimo una giornata su dieci, per le altre quasi mai. Il controllo segnala le giornate troppo piene.
6. **Niente avvenimenti che sarebbero fatti, se la scheda non li indica quel giorno.** La vita di tutti i giorni (lavoro, studio, faccende, persone, pensieri) è libera e serve, purché non diventi un fatto bello, un fatto brutto, un esercizio o un ritiro secondo le definizioni.
7. I fatti che racconti devono riconoscersi secondo `DEFINIZIONI.md`. Per un fatto brutto rimediabile fai capire che cosa la persona può ancora fare per sistemarlo; per uno non rimediabile, che non può farci niente. Per un esercizio fai capire che è un esercizio (la persona può chiamarlo esercizio o compito) e quale dei tre.
8. **La terapia.** Della seduta puoi scrivere solo che c'è stata, e solo nel giorno della seduta, il giorno prima o il giorno dopo: niente di quello che si è detto, niente compiti assegnati, niente giudizi sui progressi. Non spiegare a che cosa servono gli esercizi e non dire mai se un esercizio o la terapia hanno funzionato o no: come sta la persona lo dice solo la scheda.
9. Puoi accennare a ieri o a domani, ma lo stato di oggi non si fa capire con un confronto ("meglio di ieri"): si fa capire da com'è oggi.
10. Varia: una persona vera ha il suo modo di dire le cose, ma non usa sempre la stessa frase per lo stesso stato. Niente morali finali, niente linguaggio da terapeuta o da libro di psicologia.
11. Non nominare mai gli stati né i livelli. Sono vietate le parole "umore", "energia", "tensione", "controllo", "livello", le espressioni "nella media" e "nella norma", e le parole di `DEFINIZIONI.md` usate come etichette. Vietati anche numeri usati come punteggi, nomi tecnici di terapie o di esercizi, diagnosi, le sigle della scheda.
