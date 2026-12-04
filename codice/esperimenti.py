"""Gli esperimenti: curve di apprendimento, riassunto con le soglie, analisi dei dataset.

Una curva di apprendimento è un mondo in uno scenario di qualità dell'estrazione: per ogni numero di pazienti N della
griglia e per 10 repliche Monte Carlo si generano due dataset di N pazienti (randomizzato e osservazionale), si
stimano gli effetti con i nove stimatori e si misurano le raccomandazioni sui casi di prova. Gli stessi semi nei tre
scenari danno gli stessi pazienti, le stesse settimane e le stesse tecniche: cambia solo l'estrazione. Ogni dataset ha
i suoi casi di prova e il suo oracolo, con le settimane prima di quella di prova generate come i suoi dati.

    python -m codice.esperimenti curva SCENARIO MONDO   → risultati/curve/curva_SCENARIO_MONDO.json
    python -m codice.esperimenti riassunto              → risultati/riassunto.txt
    python -m codice.esperimenti analisi [N] [MONDO]    → risultati/analisi_dataset_MONDO.txt
    python -m codice.esperimenti appaiamento            controllo veloce: stessi pazienti nei tre scenari?

SCENARIO: ideale, realistica, sfavorevole. MONDO: principale, controllo. Una curva interrotta riprende da dove si era
fermata.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from codice import dataset as D
from codice import estrazione as X
from codice import misure as MI
from codice import modello_errore as ME
from codice import mondi as MO
from codice import percorsi as PERCORSI
from codice import simulatore as S
from codice import stimatori as ST

DATASET = {"randomizzato": 1.0, "osservazionale": 0.0}      # probabilità che la tecnica sia sorteggiata
GRIGLIA = (100, 200, 300, 500, 750, 1000, 1500, 2000)
RIP = 10
N_TEST, DRAWS = 500, 100
SEME = 500
RIFERIMENTI = ("zero", "politica_costante", "costante_vera")
SOGLIE = {"regret_norm": 0.10, "regret_mid": 0.05, "falsa_eterog": 0.10, "worst_smd": 0.10}
CHIAVI = ("regret_norm", "regret_mid", "falsa_eterog", "rpol", "pehe", "ate")


def file_curva(scenario: str, mondo: str):
    return PERCORSI.CURVE / f"curva_{scenario}_{mondo}.json"


# ---------------------------------------------------------------- una replica
def replica(mondo: dict, n: int, rng, estrazione, metodi=ST.METODI) -> dict:
    """I due dataset di n pazienti, le stime e le misure sui casi di prova. Riferimenti: "zero" (nessuna tecnica
    migliore del colloquio), "politica_costante" (a tutti la tecnica con l'ATE stimato più grande), "costante_vera"
    (a tutti la tecnica con l'ATE vero più grande)."""
    ds = mondo["ds"]
    out = {}
    for nome, p_caso in DATASET.items():
        test = mondo["test"][nome]
        tau_medio = np.array([c["tau"] for c in test]).mean(0)
        Xd, G, Y, T, ids = D.genera(n, p_caso, rng, mondo["cfg"], mondo["liv"], mondo["scala"], estrazione)
        r = {"assunzioni": MI.assunzioni(Xd, G, T)}
        stime = {"zero": np.zeros((len(test), 3)),
                 "politica_costante": np.tile(ST.ate_stimato(Xd, G, Y, T, pesato=nome == "osservazionale"),
                                              (len(test), 1)),
                 "costante_vera": np.tile(tau_medio, (len(test), 1))}
        for m in metodi:
            try:
                stime[m] = ST.stima(m, Xd, G, Y, T, ids, test)
            except Exception as e:                      # uno stimatore che fallisce non ferma la replica
                r[m] = {"errore": str(e)[:200]}
        for m, th in stime.items():
            r[m] = MI.misure(th, test, ds)
            p = MI.misure(th, test, ds, chiave="tau_persona")
            r[m]["persona"] = {k: p[k] for k in ("regret_norm", "regret_mid", "rpol")}
        out[nome] = r
    return out


# ---------------------------------------------------------------- curve di apprendimento
def curva(scenario: str, mondo: str, griglia=GRIGLIA, rip=RIP, seme=SEME, metodi=ST.METODI) -> None:
    k = MO.MONDI.index(mondo)
    mod = ME.carica() if scenario != "ideale" else None
    PERCORSI.CURVE.mkdir(parents=True, exist_ok=True)
    f = file_curva(scenario, mondo)
    ris = json.loads(f.read_text()) if f.exists() else {"scenario": scenario, "mondo": mondo, "prove": []}
    ordine = [(n, r) for n in griglia for r in range(rip)]
    fatte = [(p["n"], p["rip"]) for p in ris["prove"]]
    if fatte == ordine:
        return
    if fatte != ordine[:len(fatte)]:
        sys.exit(f"{f.name}: le repliche salvate non sono l'inizio della griglia; per mantenere l'appaiamento la curva "
                 f"si rifà da capo (cancella il file).")
    cfg, s0 = MO.mondi()[mondo], seme + 100 * k
    t0 = time.time()
    ex = S.estremi(np.random.default_rng(s0), cfg)
    liv, scala = S.funzione_livelli(ex), S.scala_livelli(ex)
    ds = MI.unita_ds(cfg, liv, np.random.default_rng(s0 + 2), X.Estrazione("ideale", ex))
    riserva = X.riserva_popolazione(cfg, liv, np.random.default_rng(s0 + 4), X.Estrazione(scenario, ex, mod, 4141 + k))
    test, ora = {}, {}
    for j, (nome, p_caso) in enumerate(DATASET.items()):
        test[nome] = D.insieme_prova(cfg, liv, scala, np.random.default_rng(s0 + 1 + 10 * j),
                                     X.Estrazione(scenario, ex, mod, 4242 + k + 10 * j, riserva),
                                     n=N_TEST, draws=DRAWS, persona=True, p_caso=p_caso)
        ora[nome] = ST.oracolo(cfg, liv, scala, test[nome], np.random.default_rng(s0 + 3 + 10 * j),
                               X.Estrazione(scenario, ex, mod, 4343 + k + 10 * j, riserva), p_caso=p_caso)
    mondo_pronto = {"cfg": cfg, "liv": liv, "scala": scala, "test": test, "ds": ds}
    tau = {b: np.array([c["tau"] for c in test[b]]) for b in test}
    ris.update({"ds": ds, "oracolo": {b: MI.misure(ora[b], test[b], ds) for b in test},
                "verita_media": {b: [float(x) for x in tau[b].mean(0)] for b in test},
                "dispersione_casi": {b: [float(x) for x in tau[b].std(0)] for b in test},
                "riserva": riserva, "persona": {b: MI.misure_persona(test[b], ds, ora[b]) for b in test}})
    print(f"{scenario} / {mondo}: mondo pronto ({time.time() - t0:.0f}s), 1 DS = {ds:.3f}", flush=True)
    rng = np.random.default_rng(seme + 1000 + 100 * k)
    estrazione = X.Estrazione(scenario, ex, mod, 5252 + k, riserva)
    if fatte:                                       # ripresa: i generatori ripartono da dove erano
        rng.bit_generator.state = ris["stato"]["rng"]
        if estrazione.errore is not None:
            estrazione.errore.rng.bit_generator.state = ris["stato"]["errore"]
    for n, r in ordine[len(fatte):]:
        t1 = time.time()
        ris["prove"].append({"n": n, "rip": r, **replica(mondo_pronto, n, rng, estrazione, metodi)})
        ris["stato"] = {"rng": rng.bit_generator.state,
                        "errore": estrazione.errore.rng.bit_generator.state if estrazione.errore else None}
        f.write_text(json.dumps(ris, indent=1))
        print(f"  {scenario} / {mondo} N={n} replica {r} ({time.time() - t1:.0f}s)", flush=True)


# ---------------------------------------------------------------- riassunto
def _media(prove, dataset, met, chiave, n):
    v = [p[dataset][met][chiave] for p in prove if p["n"] == n and met in p[dataset] and chiave in p[dataset][met]]
    return (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))) if v else (float("nan"), float("nan"))


def supera(prove, controllo, dataset, met, n) -> tuple[bool, bool]:
    """Soglie della prima domanda di ricerca (regret normalizzato, raccomandazioni clinicamente errate, meglio della
    politica costante) e, nello stesso scenario, dataset e N, della terza (falsa eterogeneità nel mondo di
    controllo)."""
    rn, rm = _media(prove, dataset, met, "regret_norm", n)[0], _media(prove, dataset, met, "regret_mid", n)[0]
    batte = _media(prove, dataset, met, "rpol", n)[0] < _media(prove, dataset, "politica_costante", "rpol", n)[0]
    rq1 = rn <= SOGLIE["regret_norm"] and rm <= SOGLIE["regret_mid"] and batte
    return rq1, rq1 and _media(controllo, dataset, met, "falsa_eterog", n)[0] <= SOGLIE["falsa_eterog"]


def migliore(prove, dataset, candidati, n, chiavi=("regret_norm", "regret_mid", "pehe")) -> tuple[str, list[str]]:
    """Lo stimatore migliore: il regret normalizzato più basso; a parità, le raccomandazioni clinicamente errate; a
    parità, la radice del PEHE. A parità vuol dire che la differenza con il primo sta entro due errori Monte Carlo
    (deviazione standard delle differenze sulle stesse repliche, divisa per la radice del numero di repliche)."""
    stesse = sorted((p for p in prove if p["n"] == n), key=lambda p: p["rip"])
    rimasti = list(candidati)
    for c in chiavi:
        if len(rimasti) == 1:
            break
        usa = [p for p in stesse if all(c in p[dataset].get(m, {}) for m in rimasti)]
        val = {m: np.array([p[dataset][m][c] for p in usa]) for m in rimasti}
        capo = min(rimasti, key=lambda m: val[m].mean())
        pari = []
        for m in rimasti:
            d = val[m] - val[capo]
            em = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
            if d.mean() <= 2 * em:
                pari.append(m)
        rimasti = pari
    ult = chiavi[-1]
    primo = min(rimasti, key=lambda m: np.mean([p[dataset][m][ult] for p in stesse if ult in p[dataset].get(m, {})]))
    return primo, [m for m in rimasti if m != primo]


def riassunto() -> str:
    """Misure di ogni stimatore per scenario, mondo, dataset e N; numero di pazienti che supera le soglie e stimatore
    migliore; misura sulla persona; costo dell'errore di estrazione (contro l'estrazione ideale, appaiato)."""
    righe = []
    dati = {(s, m): json.loads(file_curva(s, m).read_text()) for s in X.SCENARI for m in MO.MONDI
            if file_curva(s, m).exists()}
    for (scenario, mondo), ris in dati.items():
        prove = ris["prove"]
        griglia = sorted({p["n"] for p in prove})
        righe.append(f"\n=== {scenario} / {mondo}: {len(prove)} repliche, 1 DS = {ris['ds']:.3f}")
        for dataset in DATASET:
            ov = ris["oracolo"][dataset]
            righe.append(f"  -- dataset {dataset}; oracolo: " + " · ".join(f"{c} {ov[c]:.3f}" for c in CHIAVI))
            righe.append("     stimatore             N    " + "".join(f"{c:>14}" for c in CHIAVI))
            for n in griglia:
                for m in RIFERIMENTI + ST.METODI:
                    vals = [_media(prove, dataset, m, c, n) for c in CHIAVI]
                    righe.append(f"     {m:20s}{n:5d} " + "".join(f"{v:8.3f}±{e:.3f}" for v, e in vals))
                a = [p[dataset]["assunzioni"] for p in prove if p["n"] == n]
                if dataset == "osservazionale" and a:
                    wp = float(np.mean([x["worst_smd_pesato"] for x in a]))
                    righe.append(f"     assunzioni N={n}: worst-SMD {np.mean([x['worst_smd'] for x in a]):.2f} → "
                                 f"pesato {wp:.2f} (≤ 0,10: {'sì' if wp <= SOGLIE['worst_smd'] else 'no'}); "
                                 f"propensity score minimo {np.mean([x['prop_min'] for x in a]):.3f}; peso massimo "
                                 f"{np.mean([x['peso_max'] for x in a]):.0f}")
            if mondo == "principale":
                controllo = dati.get((scenario, "controllo"), {}).get("prove", [])
                for n in griglia:
                    esiti = {m: supera(prove, controllo, dataset, m, n) for m in ST.METODI}
                    rq1 = [m for m, (a1, _) in esiti.items() if a1]
                    ok = [m for m, (_, a3) in esiti.items() if a3]
                    riga = (f"     N={n}: soglie della prima domanda: {', '.join(rq1) or 'nessuno'} · e senza "
                            f"differenze inesistenti: {', '.join(ok) or 'nessuno'}")
                    if ok:
                        primo, pari = migliore(prove, dataset, ok, n)
                        riga += f" · migliore {primo}" + (f" (pari entro 2 errori MC: {', '.join(pari)})" if pari else "")
                    righe.append(riga)
            else:
                for n in griglia:
                    fuori = [m for m in ST.METODI if _media(prove, dataset, m, "falsa_eterog", n)[0] > SOGLIE["falsa_eterog"]]
                    righe.append(f"     N={n}: falsa eterogeneità oltre il 10%: {', '.join(fuori) or 'nessuno'}")
        if mondo == "principale":
            righe.append("  -- la tecnica migliore per la persona (misura in più)")
            for dataset in DATASET:
                pz = ris["persona"][dataset]
                righe.append(
                    f"     dataset {dataset}: la tecnica migliore per la persona non è quella migliore per la "
                    f"situazione nel {pz['migliore_diversa']:.0%} dei casi. Contro la persona, il sistema che conosce la "
                    f"situazione vera perde {pz['situazione_vera']['regret_norm']:.1%} (raccomandazioni clinicamente "
                    f"errate {pz['situazione_vera']['regret_mid']:.1%}), l'oracolo {pz['oracolo']['regret_norm']:.1%} "
                    f"({pz['oracolo']['regret_mid']:.1%}). Beneficio ricevuto scegliendo per la situazione: "
                    f"{pz['beneficio_ricevuto']['situazione']:.3f} DS (risposta media) e "
                    f"{pz['beneficio_ricevuto']['persona']:.3f} DS (risposta personale); traguardo "
                    f"{pz['traguardo']['situazione']:.3f} → {pz['traguardo']['persona']:.3f} DS")
                righe.append(f"     dataset {dataset}, regret normalizzato contro la situazione → contro la persona:")
                for n in griglia:
                    pezzi = []
                    for m in ("politica_costante",) + ST.METODI:
                        sit = _media(prove, dataset, m, "regret_norm", n)[0]
                        per = [p[dataset][m]["persona"]["regret_norm"] for p in prove
                               if p["n"] == n and "persona" in p[dataset].get(m, {})]
                        if per:
                            pezzi.append(f"{m} {sit:.1%}→{np.mean(per):.1%}")
                    righe.append(f"     N={n}: " + " · ".join(pezzi))
    for mondo in MO.MONDI:
        if ("ideale", mondo) not in dati:
            continue
        base = dati[("ideale", mondo)]["prove"]
        for scenario in ("realistica", "sfavorevole"):
            if (scenario, mondo) not in dati:
                continue
            altro = dati[(scenario, mondo)]["prove"]
            righe.append(f"\n=== costo dell'errore di estrazione: {scenario} contro ideale / {mondo} (policy risk in DS)")
            for dataset in DATASET:
                for m in ST.METODI + ("politica_costante",):
                    pezzi = []
                    for n in sorted({p["n"] for p in base}):
                        d = [a[dataset][m]["rpol"] - b[dataset][m]["rpol"] for a, b in zip(altro, base)
                             if a["n"] == b["n"] == n and "rpol" in a[dataset].get(m, {})
                             and "rpol" in b[dataset].get(m, {})]
                        if d:
                            pezzi.append(f"N={n} {float(np.mean(d)):+.3f}±{float(np.std(d) / np.sqrt(len(d))):.3f}")
                    righe.append(f"  {dataset:14s} {m:20s} " + " · ".join(pezzi))
    testo = "\n".join(righe)
    (PERCORSI.RISULTATI / "riassunto.txt").write_text(testo, encoding="utf-8")
    return testo


# ---------------------------------------------------------------- analisi dei dataset
NOMI_COVARIATE = ("profilo ansia", "profilo misto", "profilo stress", "profilo neutro", "umore prima", "energia prima",
                  "tensione prima", "controllo prima", "giorni negativi prima", "risolvibili prima",
                  "giorni positivi prima", "giorni di ritiro prima", "appresa respirazione", "appreso problem solving",
                  "appresa attivazione")


def analisi_dataset(n: int = 1000, mondo: str = "principale", seme: int = 777) -> str:
    """Gli stessi n pazienti nei tre scenari e nei due dataset: profili, tecniche, positività (propensity score, pesi,
    campione efficace), bilanciamento delle covariate prima e dopo la pesatura, esito, celle mancanti, e quanto
    l'estrazione cambia covariate ed esito rispetto all'estrazione ideale."""
    mod = ME.carica()
    cfg, s0 = MO.mondi()[mondo], SEME + 100 * MO.MONDI.index(mondo)
    ex = S.estremi(np.random.default_rng(s0), cfg)
    liv, scala = S.funzione_livelli(ex), S.scala_livelli(ex)
    ds = MI.unita_ds(cfg, liv, np.random.default_rng(s0 + 2), X.Estrazione("ideale", ex))
    larg = np.array([(ex[v][1] - ex[v][0]) / 5 for v in S.STATI])
    dati, mancanti = {}, {}
    for scenario in X.SCENARI:
        for nome, p_caso in DATASET.items():
            riserva = X.riserva_popolazione(cfg, liv, np.random.default_rng(s0 + 4), X.Estrazione(scenario, ex, mod, 4141))
            estrazione = X.Estrazione(scenario, ex, mod, 6262, riserva)
            dati[(scenario, nome)] = D.genera(n, p_caso, np.random.default_rng(seme), cfg, liv, scala, estrazione)
            mancanti[(scenario, nome)] = estrazione.celle_vuote / max(1, estrazione.celle_viste)
    R = [f"Analisi dei dataset: mondo {mondo}, {n} pazienti per dataset (stesso seme nei tre scenari), "
         f"1 DS = {ds:.3f} punti"]
    for nome in DATASET:
        Xi, Gi, Yi, _, _ = dati[("ideale", nome)]
        for scenario in X.SCENARI:
            Xd, G, Y, T, _ = dati[(scenario, nome)]
            Cv = D.covariate_dati(Xd, G)
            R.append(f"\n=== dataset {nome}, estrazione {scenario}: {len(T)} settimane di {n} pazienti")
            profili = sorted(set(G) | set(Gi))
            R.append("  profili: " + " · ".join(f"{g} {np.mean(G == g):.0%}" for g in profili)
                     + (f" · uguali all'estrazione ideale {np.mean(G == Gi):.0%}" if scenario != "ideale" else ""))
            R.append("  tecniche: " + " · ".join(f"{t} {np.mean(T == t):.0%}" for t in S.SEDUTE))
            celle = {(g, t): int(np.sum((G == g) & (T == t))) for g in profili for t in S.SEDUTE}
            (g0, t0), c0 = min(celle.items(), key=lambda kv: kv[1])
            R.append(f"  combinazione profilo × tecnica più rara: {g0} + {t0}, {c0} settimane")
            m = ST.logit().fit(Cv, T)
            pr, cl = m.predict_proba(Cv), list(m.classes_)
            w = 1 / np.clip(pr[np.arange(len(T)), [cl.index(t) for t in T]], ST.PROP_MIN, None)
            ess = []
            for t in S.SEDUTE:
                wt = w[T == t]
                ess.append(f"{t} {wt.sum() ** 2 / (wt ** 2).sum():.0f}/{len(wt)}")
            R.append(f"  propensity score: minimo {pr.min():.3f}, 1° percentile {np.percentile(pr.min(1), 1):.3f}, "
                     f"settimane con una tecnica sotto 0,05: {np.mean(pr.min(1) < 0.05):.0%}; peso massimo (tetto "
                     f"{1 / ST.PROP_MIN:.0f}) {w.max():.0f}; campione efficace: " + " · ".join(ess))
            grezzo, pesato = np.zeros(Cv.shape[1]), np.zeros(Cv.shape[1])
            for t in S.TECNICHE:
                a, b = T == t, T == "T0"
                sd = np.sqrt((Cv[a].var(0) + Cv[b].var(0)) / 2)
                sd[sd == 0] = 1.0
                wa, wb = w[a], w[b]
                grezzo = np.maximum(grezzo, np.abs(Cv[a].mean(0) - Cv[b].mean(0)) / sd)
                pesato = np.maximum(pesato, np.abs(wa @ Cv[a] / wa.sum() - wb @ Cv[b] / wb.sum()) / sd)
            peggiori = np.argsort(-grezzo)[:3]
            R.append("  squilibrio (SMD, il peggiore tra le tecniche contro il colloquio): " + " · ".join(
                f"{NOMI_COVARIATE[j]} {grezzo[j]:.2f}→{pesato[j]:.2f}" for j in peggiori)
                + f" · media {grezzo.mean():.2f}→{pesato.mean():.2f} · covariate sopra 0,10 dopo la pesatura: "
                + str(int(np.sum(pesato > 0.10))))
            naive = [float(np.mean(Y[T == t]) - np.mean(Y[T == "T0"])) / ds for t in S.TECNICHE]
            R.append(f"  esito: media {np.mean(Y) / ds:+.2f} DS, deviazione {np.std(Y) / ds:.2f} DS; differenza "
                     f"naive contro il colloquio (DS): " + " · ".join(f"{t} {x:+.2f}" for t, x in zip(S.TECNICHE, naive)))
            R.append(f"  celle settimanali senza nessuna giornata utile (imputate): {mancanti[(scenario, nome)]:.0%}")
            if scenario != "ideale":
                sc = np.abs(Xd[:, D.PRIMA] - Xi[:, D.PRIMA]).mean(0) / larg
                co = [np.corrcoef(Xd[:, j], Xi[:, j])[0, 1] for j in range(4)]
                fu = (Xd[:, D.EVENTI] == Xi[:, D.EVENTI]).mean(0)
                R.append("  contro l'estrazione ideale, stati della settimana prima (scarto medio in livelli; "
                         "correlazione): " + " · ".join(f"{s} {a:.2f}; {c:.2f}" for s, a, c in zip(S.STATI, sc, co)))
                R.append("  contro l'estrazione ideale, eventi della settimana prima uguali: " + " · ".join(
                    f"{x} {f:.0%}" for x, f in zip(X.FATTI_SETTIMANA, fu))
                    + f" · esito: scarto medio {np.mean(np.abs(Y - Yi)) / ds:.2f} DS, correlazione "
                      f"{np.corrcoef(Y, Yi)[0, 1]:.2f}")
    testo = "\n".join(R)
    (PERCORSI.RISULTATI / f"analisi_dataset_{mondo}.txt").write_text(testo, encoding="utf-8")
    return testo


# ---------------------------------------------------------------- controllo dell'appaiamento
def appaiamento(n: int = 30) -> None:
    """I tre scenari danno gli stessi pazienti, le stesse tecniche e covariate diverse?"""
    cfg = MO.mondi()["principale"]
    est = S.estremi(np.random.default_rng(SEME), cfg)
    liv, scala = S.funzione_livelli(est), S.scala_livelli(est)
    mod = ME.carica()
    ris = {}
    for nome in X.SCENARI:
        Xd, G, Y, T, ids = D.genera(n, 1.0, np.random.default_rng(7), cfg, liv, scala, X.Estrazione(nome, est, mod, 77))
        ris[nome] = (Xd, list(T), list(ids), Y)
    for nome in X.SCENARI[1:]:
        Xd, T, ids, Y = ris[nome]
        print(f"{nome}: stesse tecniche {T == ris['ideale'][1]} · stessi pazienti {ids == ris['ideale'][2]} · "
              f"covariate diverse dall'estrazione ideale {float(np.mean(np.abs(Xd - ris['ideale'][0]) > 1e-9)):.0%} · "
              f"esito: scarto medio {float(np.mean(np.abs(Y - ris['ideale'][3]))):.3f}")


def main() -> None:
    a = sys.argv[1:]
    if a and a[0] == "curva" and len(a) >= 3:
        griglia = tuple(n for n in GRIGLIA if len(a) < 4 or n <= int(a[3]))
        curva(a[1], a[2], griglia=griglia)
    elif a and a[0] == "riassunto":
        print(riassunto())
    elif a and a[0] == "analisi":
        print(analisi_dataset(int(a[1]) if len(a) > 1 else 1000, a[2] if len(a) > 2 else "principale"))
    elif a and a[0] == "appaiamento":
        appaiamento()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
