"""Il modello dell'errore di estrazione: stima dai 48 diari e validazione.

Stima: si confronta ciò che l'estrattore ha ricavato da ogni giornata con la verità della traccia di generazione. I
pazienti si dividono in due gruppi: il quartile meno leggibile (la quarta parte con la quota più alta di valori
estratti male) dà il profilo d'errore sfavorevole, gli altri il profilo standard. Ogni profilo è una tabella di
conteggi (estrazione.ModelloErrore la trasforma in probabilità); una riga senza dati usa quella di tutti i pazienti.

Validazione: sugli stessi 48 pazienti, le righe del dataset costruite dalle estrazioni vere si confrontano con
quelle costruite dalle estrazioni simulate dal modello (30 ripetizioni): ogni misura vera deve cadere nell'intervallo
delle simulazioni, per tutti i pazienti e per ciascun profilo.

    python -m codice.modello_errore stima        → risultati/modello_errore.json
    python -m codice.modello_errore valida [R]   → risultati/validazione_modello_errore.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

from codice import diari as Q
from codice import estrazione as X
from codice import misure as MI
from codice import mondi as MO
from codice import percorsi as PERCORSI
from codice import simulatore as S

F_MODELLO = PERCORSI.RISULTATI / "modello_errore.json"
F_VALIDAZIONE = PERCORSI.RISULTATI / "validazione_modello_errore.json"


# ---------------------------------------------------------------- stima
def _vuota() -> dict:
    return {"pazienti": [], "giorni": 0, "scritti": 0, "stati": {s: [[0] * 6 for _ in range(5)] for s in S.STATI},
            "negativo": [[0] * 3 for _ in range(3)], "altri_fatti": {f: [[0, 0], [0, 0]] for f in X.ALTRI_FATTI}}


def _aggiungi(tab: dict, ver: dict, lett: dict, pid: str) -> None:
    tab["pazienti"].append(pid)
    for k, g in ver["giornate"].items():
        if g["paz"] != pid:
            continue
        tab["giorni"] += 1
        if not g["scritto"]:
            continue
        tab["scritti"] += 1
        r, veri = lett[k], Q.fatti_della_giornata(g)
        for s in S.STATI:
            tab["stati"][s][g["livelli"][s] - 1][5 if r[s] is None else r[s] - 1] += 1
        tab["negativo"][X.categoria_negativo(veri)][X.categoria_negativo(set(r["fatti"]))] += 1
        for f in X.ALTRI_FATTI:
            tab["altri_fatti"][f][int(f in veri)][int(f in r["fatti"])] += 1


def _somma(a: dict, b: dict) -> dict:
    def mat(x, y):
        return [[u + v for u, v in zip(ra, rb)] for ra, rb in zip(x, y)]
    return {"pazienti": a["pazienti"] + b["pazienti"], "giorni": a["giorni"] + b["giorni"],
            "scritti": a["scritti"] + b["scritti"], "stati": {s: mat(a["stati"][s], b["stati"][s]) for s in S.STATI},
            "negativo": mat(a["negativo"], b["negativo"]),
            "altri_fatti": {f: mat(a["altri_fatti"][f], b["altri_fatti"][f]) for f in X.ALTRI_FATTI}}


def stima() -> dict:
    ver, lett = Q.verita(), Q.letture()
    quote = Q.quote_letti_male(ver, lett)
    sfavorevoli = Q.quartile_meno_leggibile(quote)
    tab = {"standard": _vuota(), "sfavorevole": _vuota()}
    for pid in sorted(quote):
        _aggiungi(tab["sfavorevole" if pid in sfavorevoli else "standard"], ver, lett, pid)
    tab["tutti"] = _somma(tab["standard"], tab["sfavorevole"])
    mod = {"quote_letti_male": quote, "profili": tab}
    PERCORSI.RISULTATI.mkdir(parents=True, exist_ok=True)
    F_MODELLO.write_text(json.dumps(mod, indent=1), encoding="utf-8")
    for g in ("standard", "sfavorevole"):
        t = tab[g]
        print(f"profilo {g}: {len(t['pazienti'])} pazienti, giornate annotate {t['scritti']}/{t['giorni']} "
              f"({t['scritti'] / t['giorni']:.0%})")
    return mod


def carica() -> dict:
    return json.loads(F_MODELLO.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- validazione
def _righe(ver: dict, pazienti: list[str], giornata, cfg, riserva) -> list[dict]:
    """Righe del dataset dei pazienti dati. giornata(chiave) → None (giornata non annotata) oppure (livelli, eventi)."""
    est = {v: tuple(x) for v, x in ver["estremi"].items()}
    scala = S.scala_livelli(est)
    out = []
    for pid in pazienti:
        settimane = []
        for w in range(ver["settimane"]):
            gg = []
            for d in range(7):
                r = giornata(Q.chiave(pid, w, d))
                if r is None:
                    continue
                liv, ff = r
                gg.append({"giorno": d, "valori": {s: X.centro(est[s], x) for s, x in liv.items()},
                           "fatti": X.da_parole(ff)})
            settimane.append(gg)
        cel = X.riempi([X.celle(g) for g in settimane], riserva)
        fat = [X.conta_fatti(g) for g in settimane]
        for w in range(1, ver["settimane"]):
            prima = [cel[w - 1][f"{v}s"] for v in S.STATI]
            dopo = [cel[w][f"{v}s"] for v in S.STATI]
            fp = [fat[w - 1][k] for k in X.FATTI_SETTIMANA]
            out.append({"paziente": pid, "profilo": S.profilo_settimanale(tuple(prima), fp[0], scala, cfg),
                        "prima": prima, "eventi": fp, "esito": S.malessere(prima, cfg) - S.malessere(dopo, cfg),
                        "larghezze": [(est[v][1] - est[v][0]) / 5 for v in S.STATI]})
    return out


def confronta(A: list[dict], B: list[dict], ds: float) -> dict:
    """Quanto le righe A si discostano dalle righe B degli stessi pazienti e settimane."""
    n = len(A)
    ya, yb = np.array([a["esito"] for a in A]), np.array([b["esito"] for b in B])
    return {"profilo_uguale": sum(a["profilo"] == b["profilo"] for a, b in zip(A, B)) / n,
            **{f"scarto_{s}": float(np.mean([abs(a["prima"][j] - b["prima"][j]) / a["larghezze"][j]
                                             for a, b in zip(A, B)])) for j, s in enumerate(S.STATI)},
            **{f"eventi_uguali_{k}": sum(a["eventi"][j] == b["eventi"][j] for a, b in zip(A, B)) / n
               for j, k in enumerate(X.FATTI_SETTIMANA)},
            "rumore_esito_ds": float(np.mean(np.abs(ya - yb))) / ds,
            "correlazione_esito": float(np.corrcoef(ya, yb)[0, 1])}


def valida(ripetizioni: int = 30) -> dict:
    mod, ver, lett = carica(), Q.verita(), Q.letture()
    cfg = MO.mondi()["principale"]
    est = {v: tuple(x) for v, x in ver["estremi"].items()}
    liv = S.funzione_livelli(est)
    ds = MI.unita_ds(cfg, liv, np.random.default_rng(502), X.Estrazione("ideale", est))
    riserva = X.riserva_popolazione(cfg, liv, np.random.default_rng(504), X.Estrazione("realistica", est, mod, 4141))
    profilo_di = {p: g for g in ("standard", "sfavorevole") for p in mod["profili"][g]["pazienti"]}
    pazienti = sorted(profilo_di)
    G = ver["giornate"]
    ideale = _righe(ver, pazienti, lambda k: (G[k]["livelli"], Q.fatti_della_giornata(G[k])), cfg, riserva)
    vere = _righe(ver, pazienti, lambda k: ({s: lett[k][s] for s in S.STATI}, set(lett[k]["fatti"])) if k in lett
                  else None, cfg, riserva)
    simulate = []
    for r in range(ripetizioni):
        errore = X.ModelloErrore(mod, "realistica", 9000 + r)
        corrente = {}

        def giornata(k, errore=errore, corrente=corrente):
            pid = k.split("|")[0]
            if corrente.get("pid") != pid:
                corrente["pid"] = pid
                errore.nuovo_paziente(profilo_di[pid])
            return errore.giornata(G[k]["livelli"], Q.fatti_della_giornata(G[k]))
        simulate.append(_righe(ver, pazienti, giornata, cfg, riserva))
    ris = {"ds": ds, "pazienti": len(pazienti), "ripetizioni": ripetizioni}
    print(f"pazienti {len(pazienti)} · righe {len(ideale)} · ripetizioni {ripetizioni} · 1 DS = {ds:.3f}")
    for nome, scelti in (("tutti", set(pazienti)),
                         ("profilo standard", {p for p, g in profilo_di.items() if g == "standard"}),
                         ("profilo sfavorevole", {p for p, g in profilo_di.items() if g == "sfavorevole"})):
        idx = [i for i, x in enumerate(ideale) if x["paziente"] in scelti]

        def sel(rr):
            return [rr[i] for i in idx]
        reale = confronta(sel(vere), sel(ideale), ds)
        sims = [confronta(sel(s), sel(ideale), ds) for s in simulate]
        print(f"\n-- {nome} ({len(idx)} righe), contro l'estrazione ideale")
        print(f"  {'misura':30s}{'estrazione vera':>16s}{'modello: media [2,5%-97,5%]':>32s}")
        fuori = []
        for k in reale:
            v = [s[k] for s in sims]
            lo, hi = np.percentile(v, [2.5, 97.5])
            if not lo <= reale[k] <= hi:
                fuori.append(k)
            print(f"  {k:30s}{reale[k]:16.3f}{np.mean(v):12.3f} [{lo:.3f}, {hi:.3f}]"
                  f"{'' if lo <= reale[k] <= hi else '  ← fuori'}")
        ris[nome] = {"estrazione_vera": reale, "modello": sims, "fuori": fuori}
    F_VALIDAZIONE.write_text(json.dumps(ris, indent=1), encoding="utf-8")
    return ris


def main() -> None:
    a = sys.argv[1:]
    if a and a[0] == "stima":
        stima()
    elif a and a[0] == "valida":
        valida(int(a[1]) if len(a) > 1 else 30)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
