"""I numeri del Capitolo 7, dalle curve di apprendimento salvate.

La tesi riporta quattro stimatori su nove (S-learner, T-learner, R-learner lineare, causal forest), più la politica
costante e l'oracolo. Questo script rifà con i soli quattro la regola delle soglie e la regola di parità di
esperimenti.riassunto, e controlla che il numero di pazienti necessario sia lo stesso che con tutti e nove.
Usa solo la libreria standard.

    python -m codice.capitolo7      → risultati/capitolo7.txt
"""

import json
import math
import statistics as st

from codice import percorsi as PERCORSI

SCENARI = ("ideale", "realistica", "sfavorevole")
MONDI = ("principale", "controllo")
DATASET = ("randomizzato", "osservazionale")
METODI = ("s_learner", "t_learner", "r_learner_lineare", "causal_forest")
TUTTI = ("s_learner_lineare", "s_learner", "t_learner", "x_learner", "r_learner_lineare", "causal_forest", "aipw",
         "per_profilo_pesato", "per_profilo")
CHIAVI = ("regret_norm", "regret_mid", "rpol", "falsa_eterog", "pehe", "ate")
SOGLIE = {"regret_norm": 0.10, "regret_mid": 0.05, "falsa_eterog": 0.10}


def valori(prove, ds, met, chiave, n, persona=False):
    out = []
    for p in sorted((p for p in prove if p["n"] == n), key=lambda p: p["rip"]):
        v = p[ds].get(met, {})
        if persona:
            v = v.get("persona", {})
        if chiave in v:
            out.append(v[chiave])
    return out


def media(prove, ds, met, chiave, n, persona=False):
    v = valori(prove, ds, met, chiave, n, persona)
    return (st.mean(v), st.pstdev(v) / math.sqrt(len(v))) if v else (float("nan"), float("nan"))


def main() -> None:
    dati = {(s, m): json.loads((PERCORSI.CURVE / f"curva_{s}_{m}.json").read_text())
            for s in SCENARI for m in MONDI}
    griglia = sorted({p["n"] for p in dati[("ideale", "principale")]["prove"]})
    righe = []
    scrivi = righe.append

    def supera(scen, ds, met, n):
        pm, pc = dati[(scen, "principale")]["prove"], dati[(scen, "controllo")]["prove"]
        rn, qm = media(pm, ds, met, "regret_norm", n)[0], media(pm, ds, met, "regret_mid", n)[0]
        batte = media(pm, ds, met, "rpol", n)[0] < media(pm, ds, "politica_costante", "rpol", n)[0]
        fe = media(pc, ds, met, "falsa_eterog", n)[0]
        return rn <= SOGLIE["regret_norm"] and qm <= SOGLIE["regret_mid"] and batte and fe <= SOGLIE["falsa_eterog"]

    def migliore(prove, ds, candidati, n, chiavi=("regret_norm", "regret_mid", "pehe")):
        rimasti = list(candidati)
        for c in chiavi:
            if len(rimasti) == 1:
                break
            val = {m: valori(prove, ds, m, c, n) for m in rimasti}
            capo = min(rimasti, key=lambda m: st.mean(val[m]))
            pari = []
            for m in rimasti:
                d = [a - b for a, b in zip(val[m], val[capo])]
                em = st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
                if st.mean(d) <= 2 * em:
                    pari.append(m)
            rimasti = pari
        ult = chiavi[-1]
        primo = min(rimasti, key=lambda m: st.mean(valori(prove, ds, m, ult, n)))
        return primo, [m for m in rimasti if m != primo]

    scrivi("=== A. Numero di pazienti necessario (soglie della prima e della terza domanda), 4 stimatori e 9")
    for ds in DATASET:
        for scen in SCENARI:
            pm = dati[(scen, "principale")]["prove"]
            n4 = next((n for n in griglia if any(supera(scen, ds, m, n) for m in METODI)), None)
            n9 = next((n for n in griglia if any(supera(scen, ds, m, n) for m in TUTTI)), None)
            best = ""
            if n4:
                ok = [m for m in METODI if supera(scen, ds, m, n4)]
                primo, pari = migliore(pm, ds, ok, n4)
                best = f"superano: {ok}; migliore {primo}" + (f" (pari: {pari})" if pari else "")
            scrivi(f"  {ds:14s} {scen:11s} N con 4: {n4}   N con 9: {n9}   {best}")
            for n in griglia:
                ok = [m for m in METODI if supera(scen, ds, m, n)]
                if ok:
                    primo, pari = migliore(pm, ds, ok, n)
                    scrivi(f"      N={n}: superano {ok}, migliore {primo}" + (f" (pari: {pari})" if pari else ""))

    for mondo in MONDI:
        for ds in DATASET:
            for scen in SCENARI:
                ris = dati[(scen, mondo)]
                ov = ris["oracolo"][ds]
                scrivi(f"\n=== B. {mondo} / {ds} / {scen}  (1 DS = {ris['ds']:.3f} punti)")
                scrivi("   oracolo: " + " · ".join(f"{c} {ov[c]:.3f}" for c in CHIAVI))
                scrivi("   stimatore             N  " + "".join(f"{c:>17}" for c in CHIAVI))
                for n in griglia:
                    for m in ("politica_costante",) + METODI:
                        scrivi(f"   {m:18s} {n:5d} " + "".join(
                            "{:9.3f}±{:.3f} ".format(*media(ris["prove"], ds, m, c, n)) for c in CHIAVI))

    scrivi("\n=== C. worst-SMD prima → dopo la pesatura, media sulle 10 repliche (mondo principale)")
    for ds in DATASET:
        for scen in SCENARI:
            pm = dati[(scen, "principale")]["prove"]
            pezzi = []
            for n in griglia:
                a = [p[ds]["assunzioni"] for p in pm if p["n"] == n]
                pezzi.append(f"{n}: {st.mean(x['worst_smd'] for x in a):.2f}→"
                             f"{st.mean(x['worst_smd_pesato'] for x in a):.2f}")
            scrivi(f"  {ds:14s} {scen:11s} " + " · ".join(pezzi))

    scrivi("\n=== D. Costo dell'errore di estrazione: policy risk (DS) dello scenario meno quello ideale, appaiato")
    base = dati[("ideale", "principale")]["prove"]
    for scen in ("realistica", "sfavorevole"):
        altro = dati[(scen, "principale")]["prove"]
        for ds in DATASET:
            for m in METODI + ("politica_costante",):
                pezzi = []
                for n in griglia:
                    d = [a[ds][m]["rpol"] - b[ds][m]["rpol"] for a, b in zip(altro, base) if a["n"] == b["n"] == n]
                    pezzi.append(f"{n}: {st.mean(d):+.3f}±{st.pstdev(d) / math.sqrt(len(d)):.3f}")
                scrivi(f"  {scen:11s} {ds:14s} {m:18s} " + " · ".join(pezzi))

    scrivi("\n=== E. Misura in più: contro la tecnica migliore per la persona (mondo principale)")
    for ds in DATASET:
        for scen in SCENARI:
            ris = dati[(scen, "principale")]
            pz = ris["persona"][ds]
            scrivi(f"  {ds:14s} {scen:11s} migliore diversa {pz['migliore_diversa']:.1%}; "
                   f"situazione vera: R_norm {pz['situazione_vera']['regret_norm']:.1%}, Q_MID "
                   f"{pz['situazione_vera']['regret_mid']:.1%}; oracolo: R_norm {pz['oracolo']['regret_norm']:.1%}, "
                   f"Q_MID {pz['oracolo']['regret_mid']:.1%}; beneficio ricevuto "
                   f"{pz['beneficio_ricevuto']['situazione']:.3f} (risposta media) / "
                   f"{pz['beneficio_ricevuto']['persona']:.3f} (risposta personale); traguardo "
                   f"{pz['traguardo']['situazione']:.3f} → {pz['traguardo']['persona']:.3f}")
            for n in (750, 1500, 2000):
                pezzi = []
                for m in ("politica_costante",) + METODI:
                    sit = media(ris["prove"], ds, m, "regret_norm", n)[0]
                    per = media(ris["prove"], ds, m, "regret_norm", n, persona=True)[0]
                    qm = media(ris["prove"], ds, m, "regret_mid", n, persona=True)[0]
                    pezzi.append(f"{m} {sit:.1%}→{per:.1%} (Q_MID {qm:.1%})")
                scrivi(f"      N={n}: " + " · ".join(pezzi))

    scrivi("\n=== F. Coordinate per i grafici del Capitolo 7 (percentuali, medie sulle 10 repliche)")
    for chiave, mondo, metodi in (("regret_norm", "principale", METODI + ("politica_costante",)),
                                  ("falsa_eterog", "controllo", METODI)):
        for ds in DATASET:
            for scen in SCENARI:
                ris = dati[(scen, mondo)]
                scrivi(f"  % {chiave} / {mondo} / {ds} / {scen}"
                       + (f" (oracolo {100 * ris['oracolo'][ds][chiave]:.1f})" if chiave == "regret_norm" else ""))
                for m in metodi:
                    punti = " ".join(f"({n},{100 * media(ris['prove'], ds, m, chiave, n)[0]:.1f})" for n in griglia)
                    scrivi(f"  {m:18s} coordinates {{{punti}}};")

    (PERCORSI.RISULTATI / "capitolo7.txt").write_text("\n".join(righe) + "\n", encoding="utf-8")
    print("\n".join(righe[:40]))


if __name__ == "__main__":
    main()
