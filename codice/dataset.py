"""I dataset su cui il sistema impara e i casi di prova con gli effetti veri.

Una riga del dataset è una settimana di terapia di un paziente. Colonne di X:
  0-3    stati estratti nella settimana prima (giovedì-domenica): U, E, T, C
  4-6    tecnica della seduta (T1, T2, T3; tutte 0 = colloquio di supporto)
  7-9    tecniche già apprese (T1, T2, T3)
  10-13  eventi estratti nella settimana prima: giorni con evento negativo, di cui risolvibile, con evento positivo,
         di ritiro sociale
G è il profilo clinico settimanale, T la tecnica (T0-T3), Y l'esito: indice di malessere della settimana prima meno
quello della settimana della seduta (positivo = il paziente migliora). Le covariate del sistema sono il profilo
clinico, gli stati e gli eventi della settimana prima e le tecniche apprese.
"""

from __future__ import annotations

import numpy as np

from codice import simulatore as S

SETTIMANE = 6
PROFILI = ("ansia", "dep_ansia", "stress", "neutro")      # indicatori del profilo; riferimento: depressione
PRIMA, SEDUTA, APPRESE, EVENTI = slice(0, 4), slice(4, 7), slice(7, 10), slice(10, 14)


def genera(n, p_caso, rng, cfg, liv, scala, estrazione):
    """Dataset di n pazienti. p_caso = 1: tecniche sorteggiate (dataset randomizzato); p_caso = 0: tecniche scelte dal
    terapeuta simulato (dataset osservazionale)."""
    X, G, Y, T, ids = [], [], [], [], []
    for i in range(n):
        paz = S.nuovo_paziente(rng, cfg)
        per = S.percorso(paz, SETTIMANE, p_caso, rng, cfg)
        cel, fat = estrazione.osserva(per, liv)
        for w in range(1, len(per)):
            s = per[w]
            prima = [cel[w - 1][f"{v}s"] for v in S.STATI]
            dopo = [cel[w][f"{v}s"] for v in S.STATI]
            fp = [float(fat[w - 1][k]) for k in ("negativi", "risolvibili", "positivi", "ritiri")]
            X.append(prima + [float(s["seduta"] == t) for t in S.TECNICHE]
                     + [float(t in s["apprese"]) for t in S.TECNICHE] + fp)
            G.append(S.profilo_settimanale(tuple(prima), fp[0], scala, cfg))
            Y.append(S.malessere(prima, cfg) - S.malessere(dopo, cfg))
            T.append(s["seduta"])
            ids.append(i)
    return np.array(X), np.array(G), np.array(Y), np.array(T), np.array(ids)


def insieme_prova(cfg, liv, scala, rng, estrazione, n=500, draws=100, persona=False, p_caso=1.0):
    """Casi di prova: pazienti nuovi, in una settimana sorteggiata dopo la baseline, con le settimane prima generate
    come quelle del dataset (p_caso). Per ogni caso il sistema conosce ciò che ha estratto dal diario; l'effetto vero
    "tau" di ogni tecnica, rispetto al colloquio di supporto, è l'esito atteso per un paziente nella stessa situazione
    vera, con la risposta media a ogni tecnica, mediando su `draws` imprevisti e motivazioni. Con persona=True anche
    "tau_persona": lo stesso effetto con la risposta personale del paziente."""
    casi = []
    for _ in range(n):
        paz = S.nuovo_paziente(rng, cfg)
        per = S.percorso(paz, SETTIMANE, p_caso, rng, cfg)
        cel, fat = estrazione.osserva(per, liv)
        w = int(rng.integers(1, SETTIMANE + 1))
        s = per[w]
        prima = [cel[w - 1][f"{v}s"] for v in S.STATI]
        fp = [float(fat[w - 1][k]) for k in ("negativi", "risolvibili", "positivi", "ritiri")]
        medio = {sed: [] for sed in S.SEDUTE}
        personale = {sed: [] for sed in S.SEDUTE}
        r2 = np.random.default_rng(int(rng.integers(1 << 31)))
        for _ in range(draws):
            cas, H = S.casuali(r2), float(r2.standard_normal())
            for sed in S.SEDUTE:
                g, _ = S.settimana(paz, s["inizio"], sed, set(s["apprese"]), H, cas, w, cfg, risposta_media=True)
                lv = {v: [liv(v, gg["x"][v]) for gg in g] for v in S.STATI}
                medio[sed].append(S.malessere(tuple(np.mean(lv[v][3:]) for v in S.STATI), cfg))
                if persona:
                    g, _ = S.settimana(paz, s["inizio"], sed, set(s["apprese"]), H, cas, w, cfg, risposta_media=False)
                    personale[sed].append(S.malessere(tuple(np.mean([liv(v, gg["x"][v]) for gg in g][3:])
                                                            for v in S.STATI), cfg))
        caso = {"profilo": S.profilo_settimanale(tuple(prima), fp[0], scala, cfg), "eventi_prima": fp,
                "prima": prima, "apprese": [float(t in s["apprese"]) for t in S.TECNICHE],
                "tau": [np.mean(medio["T0"]) - np.mean(medio[t]) for t in S.TECNICHE]}
        if persona:
            caso["tau_persona"] = [np.mean(personale["T0"]) - np.mean(personale[t]) for t in S.TECNICHE]
        casi.append(caso)
    return casi


def covariate(G, prima, eventi=None, apprese=None):
    """Indicatori del profilo clinico, stati della settimana prima e, se dati, eventi e tecniche apprese."""
    cols = [np.array([g == x for g in G], float) for x in PROFILI] + [prima]
    if eventi is not None:
        cols.append(eventi)
    if apprese is not None:
        cols.append(apprese)
    return np.column_stack(cols)


def covariate_dati(X, G) -> np.ndarray:
    return covariate(G, X[:, PRIMA], X[:, EVENTI], X[:, APPRESE])


def covariate_casi(casi) -> np.ndarray:
    return covariate(np.array([c["profilo"] for c in casi]), np.array([c["prima"] for c in casi]),
                     np.array([c["eventi_prima"] for c in casi]), np.array([c["apprese"] for c in casi]))
