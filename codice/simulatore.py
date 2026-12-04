"""Il simulatore: pazienti virtuali, le loro giornate e la loro risposta alle tecniche.

Ogni giorno il paziente ha quattro stati su una scala da 1 a 9, con 5 = livello normale: umore (U), energia (E),
tensione (T) e senso di controllo (C). Per umore, energia e controllo i valori sotto il 5 indicano malessere, per la
tensione i valori sopra il 5. Ogni giorno possono capitare eventi di vita (un evento negativo, che può essere
risolvibile, un evento positivo, una giornata di ritiro sociale) e il paziente può fare l'esercizio delle tecniche
apprese.

Le tecniche si indicano con un codice: T0 colloquio di supporto, T1 respirazione lenta, T2 problem solving, T3
attivazione comportamentale (nelle formule della tesi a = 0, 1, 2, 3). Ogni esercizio agisce su uno stato: la
respirazione sulla tensione, il problem solving sul senso di controllo, l'attivazione sull'energia.

Un paziente è seguito per sette settimane: la settimana 0 è la baseline (lista d'attesa), poi sei settimane con una
seduta il lunedì.
"""

from __future__ import annotations

import copy
import math

import numpy as np

STATI = ("U", "E", "T", "C")
ORDINE = ("C", "E", "T", "U")              # ordine in cui si aggiornano gli stati nella giornata
TECNICHE = ("T1", "T2", "T3")              # tecniche con un esercizio
SEDUTE = ("T0",) + TECNICHE                # tecniche che il terapeuta può usare in seduta
QUADRI = ("depressione", "ansia", "dep_ansia", "stress")   # dep_ansia = quadro misto, stress = stress-adattamento
PARTI = (("m", (0, 1, 2)), ("s", (3, 4, 5, 6)))           # lunedì-mercoledì e giovedì-domenica
VERSO = {"U": -1, "E": -1, "T": +1, "C": -1}               # verso del peggio rispetto al livello normale

# Punto tipico di ogni quadro clinico (U, E, T, C), dai punteggi del lessico NRC VAD.
PUNTI_TIPICI = {
    "neutro": (5.0, 5.0, 5.0, 5.0),
    "depressione": (2.1, 3.6, 5.0, 2.5),
    "ansia": (2.5, 5.0, 7.8, 3.8),
    "dep_ansia": (2.3, 3.6, 7.8, 3.2),
    "stress": (3.0, 5.0, 6.7, 4.4),
}

CONFIG = {
    "punti_tipici": PUNTI_TIPICI,
    "quote_quadri": (0.25, 0.15, 0.30, 0.30),
    "gravita": (0.35, 0.75),                       # il livello di base sta tra il normale e il punto tipico
    "sd_livello": 0.4,
    "stress": {"eventi_x": 2.0, "dimezzamento": 6.0},
    "persistenza": {"C": 0.70, "E": 0.70, "T": 0.65, "U": 0.45},
    "dentro": {("C", "T"): -0.50, ("T", "U"): -0.45, ("E", "U"): 0.35},   # legami tra gli stati nella giornata
    "sd_rumore": 0.55,
    "bersaglio": {"T1": "T", "T2": "C", "T3": "E"},
    "forza": {"T1": (0.0, 0.0), "T2": (0.0, 0.0), "T3": (0.0, 0.0)},     # dalla taratura: (a sul bersaglio, b sul malessere)
    "lontananza": (2.0, 1.5),                      # effetto più grande se il bersaglio è lontano dal normale
    "controllo_attenua": 0.5,                      # il senso di controllo attenua gli eventi negativi
    "rendimenti_decrescenti": 0.10,
    "beneficio_seduta": (0.10, 3),                 # piccolo beneficio di ogni seduta, nei primi 3 giorni
    "sd_risposta": 0.35,                           # risposta personale a una tecnica
    "aderenza": {"assegnata": 0.72, "appresa": 0.20, "energia": 0.35, "motivazione": 0.60},
    "motivazione_stato": {"E": 0.08, "C": 0.08},
    "eventi": {"negativo": (0.12, {"T": 0.9, "U": -0.6, "C": -0.4}), "positivo": (0.10, {"U": 0.7, "E": 0.4})},
    "terapeuta": {"forza": 1.6, "scala": 1.5, "uniforme": 0.10},
    "pesi": (1.0, 1.0, 1.0, 0.0),                  # indice di malessere: umore, energia e tensione
    "fatti": {"risolvibile": 0.5, "preoccupazione": 0.5},
    "ritiro": {"base": 0.10, "energia": 0.8, "umore": 0.4},
    "profili": {"soglia": 0.5, "negativi_min": 2},
    "indicazioni": None,                           # efficacia legata all'indicazione clinica (mondo principale)
}


def cfg_con(base=None, **kw) -> dict:
    """Copia di una configurazione con alcuni valori cambiati."""
    c = copy.deepcopy(base or CONFIG)
    c.update(kw)
    return c


def _sig(z):
    return 1.0 / (1.0 + math.exp(-z))


def _logit(p):
    return math.log(p / (1 - p))


def schiaccia(z: float) -> float:
    """Tiene lo stato dentro la scala da 1 a 9."""
    return 5.0 + 4.0 * math.tanh((z - 5.0) / 4.0)


def malessere(x, cfg=CONFIG) -> float:
    """Indice di malessere: distanza dal livello normale, contando solo la parte dalla parte sbagliata."""
    return math.sqrt(sum(w * max(0.0, VERSO[v] * (xi - 5.0)) ** 2 for w, v, xi in zip(cfg["pesi"], STATI, x)))


def profilo_settimanale(x, negativi_prima: float, scala: dict, cfg=CONFIG) -> str:
    """Profilo clinico settimanale, da ciò che si legge nel diario: depressione se umore ed energia sono almeno mezzo
    livello sotto il normale, ansia se la tensione è almeno mezzo livello sopra, quadro misto se valgono tutte e due,
    nessun problema ("neutro") altrimenti; stress-adattamento se c'è un problema e nella settimana prima sono stati
    raccontati almeno due giorni con un evento negativo."""
    s = cfg["profili"]
    z = {v: (xi - scala[v][0]) / scala[v][1] for v, xi in zip(STATI, x)}
    dep = (max(0.0, -z["U"]) + max(0.0, -z["E"])) / 2 >= s["soglia"]
    ans = max(0.0, z["T"]) >= s["soglia"]
    if not (dep or ans):
        return "neutro"
    if negativi_prima >= s["negativi_min"]:
        return "stress"
    return "dep_ansia" if dep and ans else ("depressione" if dep else "ansia")


def indicazioni(ieri: dict, storia: list, cfg=CONFIG) -> dict:
    """Indicazione clinica di ogni tecnica: respirazione se ieri la tensione era alta, problem solving se negli ultimi
    sette giorni c'è stato un problema risolvibile, attivazione se negli ultimi sette giorni ci sono state almeno due
    giornate di ritiro sociale."""
    ult = storia[-7:]
    return {"T1": ieri["T"] - 5.0 >= cfg["indicazioni"]["soglia_T"],
            "T2": any(h["risolvibile"] for h in ult),
            "T3": sum(h["ritiro"] for h in ult) >= cfg["indicazioni"]["ritiri_min"]}


# ---------------------------------------------------------------- pazienti e settimane
def nuovo_paziente(rng, cfg=CONFIG) -> dict:
    """Quadro clinico, gravità, livello di base di ogni stato e risposta personale a ogni tecnica."""
    quadro = QUADRI[rng.choice(4, p=cfg["quote_quadri"])]
    g = float(rng.uniform(*cfg["gravita"]))
    neutro, tip = cfg["punti_tipici"]["neutro"], cfg["punti_tipici"][quadro]
    base = {v: neutro[i] + g * (tip[i] - neutro[i]) + cfg["sd_livello"] * rng.standard_normal()
            for i, v in enumerate(STATI)}
    risposta = {t: max(0.0, 1.0 + cfg["sd_risposta"] * rng.standard_normal()) for t in TECNICHE}
    stressore_risolvibile = bool(rng.random() < cfg["fatti"]["risolvibile"])
    return {"quadro": quadro, "gravita": g, "base": base, "risposta": risposta,
            "stressore_risolvibile": stressore_risolvibile}


def casuali(rng) -> dict:
    """Numeri casuali di una settimana: rumore degli stati, eventi, aderenza agli esercizi, altri fatti del giorno."""
    return {"rumore": rng.standard_normal((7, 4)), "eventi": rng.random((7, 2)), "aderenza": rng.random((7, 3)),
            "fatti": rng.random((7, 3))}


def stato_inizio() -> dict:
    return {"scarto": {v: 0.0 for v in STATI}, "pratica": {t: 0 for t in TECNICHE}, "storia": []}


def _fattore_stress(paz, w, cfg) -> float:
    """Nello stress-adattamento il problema si risolve piano: il suo peso si dimezza ogni sei settimane."""
    if paz["quadro"] != "stress":
        return 1.0
    return 0.5 ** (w / cfg["stress"]["dimezzamento"])


def base_settimana(paz, w, cfg=CONFIG) -> dict:
    """Livello di base nella settimana w."""
    f = _fattore_stress(paz, w, cfg)
    return {v: 5.0 + f * (paz["base"][v] - 5.0) for v in STATI}


def settimana(paz, inizio, seduta, apprese, H, cas, w, cfg=CONFIG, risposta_media=False):
    """Sette giorni del paziente. seduta = tecnica della seduta del lunedì (None nella settimana di baseline);
    apprese = tecniche già apprese; H = motivazione della settimana; risposta_media = True usa la risposta media a
    ogni tecnica invece di quella personale (serve per gli effetti veri)."""
    scarto, pratica, storia = dict(inizio["scarto"]), dict(inizio["pratica"]), list(inizio["storia"])
    base = base_settimana(paz, w, cfg)
    p_neg = cfg["eventi"]["negativo"][0]
    stress = paz["quadro"] == "stress"
    if stress:
        p_neg *= 1.0 + (cfg["stress"]["eventi_x"] - 1.0) * _fattore_stress(paz, w, cfg)
    p_preocc = cfg["fatti"]["preoccupazione"] * _fattore_stress(paz, w, cfg) if stress else 0.0
    giorni = []
    for d in range(7):
        ieri = {v: schiaccia(base[v] + scarto[v]) for v in STATI}
        ind = indicazioni(ieri, storia, cfg) if cfg["indicazioni"] is not None else None
        fatti = []
        for j, t in enumerate(TECNICHE):
            if t == seduta:
                p0 = cfg["aderenza"]["assegnata"]
            elif t in apprese:
                p0 = cfg["aderenza"]["appresa"]
            else:
                continue
            z = _logit(p0) + cfg["aderenza"]["energia"] * (ieri["E"] - 5) + cfg["aderenza"]["motivazione"] * H
            if cas["aderenza"][d, j] < _sig(z):
                fatti.append(t)
        neg = bool(cas["eventi"][d, 0] < p_neg)
        pos = bool(cas["eventi"][d, 1] < cfg["eventi"]["positivo"][0])
        spinta = {v: 0.0 for v in STATI}
        for t in fatti:
            bers = cfg["bersaglio"][t]
            eccesso = max(0.0, VERSO[bers] * (ieri[bers] - 5.0))
            a1, rif = cfg["lontananza"]
            f = (a1 + eccesso) / (a1 + rif)
            f /= 1.0 + cfg["rendimenti_decrescenti"] * pratica[t] / 7.0
            f *= 1.0 if risposta_media else paz["risposta"][t]
            if ind is not None:
                f *= cfg["indicazioni"]["pieno"] if ind[t] else cfg["indicazioni"]["altrimenti"]
            a, b = cfg["forza"][t]
            spinta[bers] += -VERSO[bers] * a * f
            spinta["U"] += b * f
            spinta["T"] -= b * f
            pratica[t] += 1
        if seduta is not None and d < cfg["beneficio_seduta"][1]:
            spinta["U"] += cfg["beneficio_seduta"][0]
            spinta["T"] -= cfg["beneficio_seduta"][0]
        attenua = 1.0 + cfg["controllo_attenua"] * float(np.clip((5.0 - ieri["C"]) / 4.0, -1, 1))
        nuovo = {}
        for k, v in enumerate(ORDINE):
            x = cfg["persistenza"][v] * scarto[v] + cfg["sd_rumore"] * cas["rumore"][d, k]
            x += sum(wt * nuovo[a_] for (a_, b_), wt in cfg["dentro"].items() if b_ == v)
            x += cfg["motivazione_stato"].get(v, 0.0) * H
            x += spinta[v]
            if neg:
                x += attenua * cfg["eventi"]["negativo"][1].get(v, 0.0)
            if pos:
                x += cfg["eventi"]["positivo"][1].get(v, 0.0)
            nuovo[v] = x
        scarto = nuovo
        oggi = {v: schiaccia(base[v] + scarto[v]) for v in STATI}
        risolvibile = neg and bool(cas["fatti"][d, 0] < cfg["fatti"]["risolvibile"])
        preocc = bool(cas["fatti"][d, 1] < p_preocc)
        r = cfg["ritiro"]
        p_rit = _sig(_logit(r["base"]) - r["energia"] * (oggi["E"] - 5) - r["umore"] * (oggi["U"] - 5))
        ritiro = ("T3" not in fatti) and bool(cas["fatti"][d, 2] < p_rit)
        problema_risolvibile = risolvibile or (preocc and paz["stressore_risolvibile"])
        storia = (storia + [{"risolvibile": problema_risolvibile, "ritiro": ritiro}])[-7:]
        giorni.append({"x": oggi, "esercizi": fatti, "positivo": pos, "ritiro": ritiro,
                       "negativo": neg or preocc, "risolvibile": problema_risolvibile})
    return giorni, {"scarto": scarto, "pratica": pratica, "storia": storia}


def scegli(a_caso: bool, ultimi: dict, rng, cfg=CONFIG) -> str:
    """Tecnica della seduta: sorteggiata, oppure scelta dal terapeuta simulato in base allo stato raccontato nei giorni
    prima (tensione alta → respirazione, controllo basso → problem solving, energia bassa → attivazione), con il 10%
    di scelte a caso."""
    if a_caso:
        return SEDUTE[rng.integers(4)]
    tp = cfg["terapeuta"]
    s = tp["forza"] * (np.array([0.0, ultimi["T"] - 5, 5 - ultimi["C"], 5 - ultimi["E"]]) / tp["scala"])
    p = np.exp(s - s.max())
    p = (1 - tp["uniforme"]) * p / p.sum() + tp["uniforme"] / 4
    return SEDUTE[rng.choice(4, p=p)]


def percorso(paz, settimane, p_caso, rng, cfg=CONFIG, seduta_fissa=None) -> list[dict]:
    """La settimana di baseline e `settimane` settimane di terapia. La tecnica è sorteggiata con probabilità p_caso,
    altrimenti la sceglie il terapeuta; con seduta_fissa è sempre quella."""
    st = stato_inizio()
    H = float(rng.standard_normal())
    cas = casuali(rng)
    giorni, fine = settimana(paz, st, None, set(), H, cas, 0, cfg)
    out = [{"settimana": 0, "seduta": None, "apprese": [], "inizio": st, "giorni": giorni}]
    st, apprese = fine, set()
    for w in range(1, settimane + 1):
        ultimi = {v: float(np.mean([g["x"][v] for g in out[-1]["giorni"][3:]])) for v in STATI}
        H = float(rng.standard_normal())
        a_caso = bool(rng.random() < p_caso)
        sed = seduta_fissa or scegli(a_caso, ultimi, rng, cfg)
        cas = casuali(rng)
        giorni, fine = settimana(paz, st, sed, apprese, H, cas, w, cfg)
        out.append({"settimana": w, "seduta": sed, "apprese": sorted(apprese), "inizio": st, "giorni": giorni})
        st = fine
        if sed != "T0":
            apprese.add(sed)
    return out


# ---------------------------------------------------------------- scala dei livelli
def estremi(rng, cfg=CONFIG, n=400, w=6) -> dict:
    """1° e 99° percentile di ogni stato su n pazienti simulati: gli estremi della scala a cinque livelli."""
    xs = {v: [] for v in STATI}
    for _ in range(n):
        for s in percorso(nuovo_paziente(rng, cfg), w, 1.0, rng, cfg):
            for g in s["giorni"]:
                for v in STATI:
                    xs[v].append(g["x"][v])
    return {v: (float(np.percentile(x, 1)), float(np.percentile(x, 99))) for v, x in xs.items()}


def funzione_livelli(estremi: dict, K: int = 5):
    """Valore sulla scala 1-9 → centro del suo livello: K livelli larghi uguali tra i due estremi."""
    def f(v, x):
        lo, hi = estremi[v]
        w = (hi - lo) / K
        k = min(max(math.floor((x - lo) / w), 0), K - 1)
        return lo + (k + 0.5) * w
    return f


def scala_livelli(estremi: dict, K: int = 5) -> dict:
    """{stato: (centro del livello che contiene il 5, larghezza di un livello)}."""
    out = {}
    for v, (lo, hi) in estremi.items():
        w = (hi - lo) / K
        k = min(max(math.floor((5.0 - lo) / w), 0), K - 1)
        out[v] = (lo + (k + 0.5) * w, w)
    return out


def livello_intero(x: float, lo: float, hi: float, K: int = 5) -> int:
    """Centro di un livello → livello da 1 a K."""
    w = (hi - lo) / K
    return int(min(max(round((x - lo) / w - 0.5), 0), K - 1)) + 1
