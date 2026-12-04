"""L'estrazione dal diario nei tre scenari di qualità, e le celle settimanali che ne ricava il sistema.

- ideale: ogni giorno si conoscono tutti e quattro gli stati, al loro livello da 1 a 5, e tutti gli eventi accaduti;
- realistica: le giornate passano per il modello dell'errore di estrazione stimato sui 48 diari (modello_errore.py).
  Ogni paziente simulato prende il profilo d'errore sfavorevole con probabilità 1/4 e quello standard altrimenti, e lo
  tiene per tutte le settimane;
- sfavorevole: tutti i pazienti con il profilo d'errore sfavorevole.

Il modello dell'errore ha un generatore di numeri casuali suo: pazienti, giornate e tecniche restano gli stessi nei
tre scenari, e i confronti tra scenari sono appaiati.

Dalle giornate estratte il sistema ricava, per ogni settimana, le celle: la media di ogni stato da lunedì a mercoledì
(chiave "Um", "Em", ...) e da giovedì a domenica ("Us", ...), più i giorni con ciascun evento. Una cella senza nessuna
giornata utile si riempie con la media delle celle dello stesso stato già osservate per quel paziente, solo nel
passato; se non ce n'è nessuna, con il valore di riserva: la media di quella settimana su altri pazienti letti nello
stesso scenario.

Le giornate lette usano il vocabolario dell'estrattore: brutto (evento negativo), cambiabile (risolvibile), bello
(evento positivo), respiro, problemi, attivita (i tre esercizi), ritirata (giornata di ritiro sociale).
"""

from __future__ import annotations

import math

import numpy as np

from codice import simulatore as S

SCENARI = ("ideale", "realistica", "sfavorevole")
QUOTA_SFAVOREVOLE = 0.25
ESERCIZI = {"respiro": "T1", "problemi": "T2", "attivita": "T3"}
ALTRI_FATTI = ("bello", "respiro", "problemi", "attivita", "ritirata")
FATTI_SETTIMANA = ("negativi", "risolvibili", "positivi", "ritiri")
RISERVA = 5.0


# ---------------------------------------------------------------- conversioni
def fatti_veri(g: dict) -> dict:
    """Eventi di un giorno del simulatore."""
    return {"negativo": bool(g["negativo"]), "risolvibile": bool(g["negativo"] and g["risolvibile"]),
            "positivo": bool(g["positivo"]), "ritiro": bool(g["ritiro"]), "esercizi": list(g["esercizi"])}


def in_parole(f: dict) -> set[str]:
    """Eventi di un giorno → parole dell'estrattore."""
    return ({"brutto"} if f["negativo"] else set()) | ({"cambiabile"} if f["risolvibile"] else set()) | \
           ({"bello"} if f["positivo"] else set()) | ({"ritirata"} if f["ritiro"] else set()) | \
           {n for n, t in ESERCIZI.items() if t in f["esercizi"]}


def da_parole(s: set[str]) -> dict:
    """Parole dell'estrattore → eventi di un giorno."""
    return {"negativo": "brutto" in s, "risolvibile": "brutto" in s and "cambiabile" in s, "positivo": "bello" in s,
            "ritiro": "ritirata" in s, "esercizi": [t for n, t in ESERCIZI.items() if n in s]}


def categoria_negativo(s: set[str]) -> int:
    """0 nessun evento negativo, 1 negativo non risolvibile, 2 negativo risolvibile."""
    return 0 if "brutto" not in s else (2 if "cambiabile" in s else 1)


def centro(estremi: tuple, k: int | None) -> float:
    """Livello da 1 a 5 → centro del livello sulla scala 1-9 (nan se lo stato non è stato trovato)."""
    lo, hi = estremi
    return lo + (k - 0.5) * (hi - lo) / 5 if k else float("nan")


# ---------------------------------------------------------------- modello dell'errore di estrazione
def _righe_prob(conti: list[list[int]], riserva: list[list[int]]) -> list[np.ndarray]:
    """Righe normalizzate; una riga senza dati usa quella di tutti i pazienti e, se è vuota anche quella, la lettura
    esatta."""
    out = []
    for k, (r, rr) in enumerate(zip(conti, riserva)):
        r = np.array(r, float) if sum(r) else np.array(rr, float)
        if not r.sum():
            r = np.eye(len(r))[k]
        out.append(r / r.sum())
    return out


def _probabilita(tab: dict, tutti: dict) -> dict:
    return {"scritto": tab["scritti"] / tab["giorni"],
            "stati": {s: _righe_prob(tab["stati"][s], tutti["stati"][s]) for s in S.STATI},
            "negativo": _righe_prob(tab["negativo"], tutti["negativo"]),
            "altri_fatti": {f: [(m[0][1] / sum(m[0])) if sum(m[0]) else (t[0][1] / max(1, sum(t[0]))),
                                (m[1][1] / sum(m[1])) if sum(m[1]) else (t[1][1] / max(1, sum(t[1])))]
                            for f, m, t in ((f, tab["altri_fatti"][f], tutti["altri_fatti"][f]) for f in ALTRI_FATTI)}}


class ModelloErrore:
    """Riproduce gli errori dell'estrattore. Per ogni profilo d'errore conosce la probabilità che una giornata sia
    annotata, per ogni stato e livello vero la probabilità di ogni livello estratto e di "non trovato", per l'evento
    negativo la matrice tra nessuno, non risolvibile e risolvibile, per gli altri eventi la probabilità di estrarli
    quando ci sono e quando non ci sono. L'errore dipende solo dal valore vero e dal profilo."""

    def __init__(self, modello: dict, scenario: str, seme: int):
        if scenario not in ("realistica", "sfavorevole"):
            raise ValueError(scenario)
        p = modello["profili"]
        self.p = {k: _probabilita(p[k], p["tutti"]) for k in ("standard", "sfavorevole")}
        self.scenario, self.rng = scenario, np.random.default_rng(seme)
        self.cur = None

    def nuovo_paziente(self, profilo: str | None = None) -> str:
        if profilo is None:
            profilo = ("sfavorevole" if self.scenario == "sfavorevole" or self.rng.random() < QUOTA_SFAVOREVOLE
                       else "standard")
        self.cur = self.p[profilo]
        return profilo

    def giornata(self, livelli: dict[str, int], veri: set[str]) -> tuple[dict, set] | None:
        """None se quel giorno il paziente non scrive; altrimenti livelli estratti (None = non trovato) ed eventi."""
        p = self.cur
        if self.rng.random() >= p["scritto"]:
            return None
        letti = {}
        for s in S.STATI:
            j = int(self.rng.choice(6, p=p["stati"][s][livelli[s] - 1]))
            letti[s] = None if j == 5 else j + 1
        fatti = set()
        cb = int(self.rng.choice(3, p=p["negativo"][categoria_negativo(veri)]))
        if cb >= 1:
            fatti.add("brutto")
        if cb == 2:
            fatti.add("cambiabile")
        for f in ALTRI_FATTI:
            if self.rng.random() < p["altri_fatti"][f][int(f in veri)]:
                fatti.add(f)
        return letti, fatti


# ---------------------------------------------------------------- celle settimanali
def celle(giornate: list[dict]) -> dict:
    """Media di ogni stato da lunedì a mercoledì e da giovedì a domenica (nan se nessuna giornata ne parla)."""
    out = {}
    for m, gg in S.PARTI:
        for v in S.STATI:
            vals = [a["valori"][v] for a in giornate if a["giorno"] in gg and not math.isnan(a["valori"][v])]
            out[f"{v}{m}"] = float(np.mean(vals)) if vals else float("nan")
    return out


def riempi(cel: list[dict], riserva: dict | None = None) -> list[dict]:
    """Imputazione con la media individuale, solo sul passato: una cella vuota prende la media delle celle osservate
    prima di lei; se non ce n'è nessuna, il valore di riserva della sua settimana (o il livello normale)."""
    ordine = [(i, m) for i in range(len(cel)) for m, _ in S.PARTI]
    for v in S.STATI:
        viste = []
        for i, m in ordine:
            x = cel[i][f"{v}{m}"]
            if math.isnan(x):
                if viste:
                    cel[i][f"{v}{m}"] = float(np.mean(viste))
                elif riserva is None:
                    cel[i][f"{v}{m}"] = RISERVA
                else:
                    cel[i][f"{v}{m}"] = riserva[v][min(i, len(riserva[v]) - 1)]
            else:
                viste.append(x)
    return cel


def conta_fatti(giornate: list[dict]) -> dict:
    """Giorni della settimana con ciascun evento."""
    f = [a["fatti"] for a in giornate]
    return {"negativi": sum(x["negativo"] for x in f), "risolvibili": sum(x["risolvibile"] for x in f),
            "positivi": sum(x["positivo"] for x in f), "ritiri": sum(x["ritiro"] for x in f)}


class Estrazione:
    """Ciò che il sistema ricava dal diario di un paziente, in uno scenario."""

    def __init__(self, scenario: str, estremi: dict, modello: dict | None = None, seme: int = 0,
                 riserva: dict | None = None):
        if scenario not in SCENARI:
            raise ValueError(scenario)
        self.scenario, self.estremi, self.riserva = scenario, estremi, riserva
        self.errore = ModelloErrore(modello, scenario, seme) if scenario != "ideale" else None
        self.celle_viste = self.celle_vuote = 0       # celle di giovedì-domenica, prima di riempirle

    def giornate(self, per: list[dict], liv) -> list[list[dict]]:
        """Per ogni settimana del percorso, le giornate estratte: {giorno, valori sulla scala 1-9, fatti}."""
        if self.errore:
            self.errore.nuovo_paziente()
        settimane = []
        for s in per:
            gg = []
            for d, g in enumerate(s["giorni"]):
                vals, ff = {v: liv(v, g["x"][v]) for v in S.STATI}, fatti_veri(g)
                if self.errore:
                    livelli = {v: S.livello_intero(vals[v], *self.estremi[v]) for v in S.STATI}
                    r = self.errore.giornata(livelli, in_parole(ff))
                    if r is None:
                        continue
                    vals = {v: centro(self.estremi[v], r[0][v]) for v in S.STATI}
                    ff = da_parole(r[1])
                gg.append({"giorno": d, "valori": vals, "fatti": ff})
            settimane.append(gg)
        return settimane

    def osserva(self, per: list[dict], liv, riempite: bool = True) -> tuple[list[dict], list[dict]]:
        """Celle settimanali (riempite, se richiesto) e conteggi degli eventi di ogni settimana."""
        settimane = self.giornate(per, liv)
        cel = [celle(g) for g in settimane]
        for c in cel:
            for v in S.STATI:
                self.celle_viste += 1
                self.celle_vuote += math.isnan(c[f"{v}s"])
        if riempite:
            cel = riempi(cel, self.riserva)
        return cel, [conta_fatti(g) for g in settimane]


def riserva_popolazione(cfg, liv, rng, estrazione: Estrazione, settimane: int = 6, n: int = 400) -> dict:
    """Valore di riserva: per ogni stato e ogni settimana, la media dei valori estratti su n pazienti a parte (tecniche
    sorteggiate), letti nello scenario di `estrazione`."""
    raccolta = {v: [[] for _ in range(settimane + 1)] for v in S.STATI}
    for _ in range(n):
        per = S.percorso(S.nuovo_paziente(rng, cfg), settimane, 1.0, rng, cfg)
        cel, _ = estrazione.osserva(per, liv, riempite=False)
        for w, c in enumerate(cel):
            for v in S.STATI:
                raccolta[v][w] += [c[f"{v}{m}"] for m, _ in S.PARTI if not math.isnan(c[f"{v}{m}"])]
    return {v: [float(np.mean(x)) if x else RISERVA for x in raccolta[v]] for v in S.STATI}
