"""Le misure con cui si giudicano le raccomandazioni, e l'unità in cui si esprimono.

Tutte le grandezze sono in deviazioni standard (DS): 1 DS è la deviazione standard tra pazienti dell'indice di
malessere nella settimana di baseline. Il sistema raccomanda, per ogni caso di prova, la tecnica con l'effetto stimato
più grande (il colloquio di supporto se nessuna supera zero).

  regret_norm    regret normalizzato: parte del guadagno possibile che si perde seguendo le raccomandazioni
  regret_mid     raccomandazioni clinicamente errate: quota di casi con un regret di almeno una MID (0,24 DS)
  falsa_eterog   falsa eterogeneità: quota di casi in cui la stima dice che la tecnica raccomandata batte un'altra di
                 almeno una MID, e non è vero (tra le sole tre tecniche con un esercizio)
  rpol           policy risk: regret medio, in DS
  pehe           radice del PEHE: errore quadratico medio tra effetto stimato e vero, in DS, media sulle tre tecniche
  ate            errore assoluto sull'effetto medio (ATE), in DS, media sulle tre tecniche
"""

from __future__ import annotations

import numpy as np

from codice import dataset as D
from codice import simulatore as S
from codice.stimatori import logit

MID_DS = 0.24


def misure(th, test, ds, chiave="tau") -> dict:
    """Misure delle stime `th` contro gli effetti veri `chiave` dei casi di prova: "tau" (la tecnica migliore per la
    situazione) oppure "tau_persona" (la tecnica migliore per la persona, con la sua risposta personale)."""
    tau = np.array([c[chiave] for c in test])
    piena, piena_h = np.c_[np.zeros(len(tau)), tau], np.c_[np.zeros(len(tau)), th]
    scelta = piena_h.argmax(1)
    righe = np.arange(len(tau))
    regret = piena.max(1) - piena[righe, scelta]
    b = th.argmax(1)
    stima_batte = th[righe, b][:, None] - th >= MID_DS * ds
    vero_batte = tau[righe, b][:, None] - tau >= MID_DS * ds
    return {"pehe": float(np.mean(np.sqrt(np.mean((th - tau) ** 2, 0)))) / ds,
            "ate": float(np.mean(np.abs(th.mean(0) - tau.mean(0)))) / ds,
            "rpol": float(np.mean(regret)) / ds,
            "regret_norm": float(np.mean(regret) / max(np.mean(piena.max(1)), 1e-9)),
            "regret_mid": float(np.mean(regret >= MID_DS * ds)),
            "falsa_eterog": float(np.mean(np.any(stima_batte & ~vero_batte, axis=1)))}


def assunzioni(X, G, T) -> dict:
    """Bilanciamento e positività: worst-SMD delle covariate tra ogni tecnica e il colloquio, prima e dopo la pesatura
    con il propensity score; propensity score minimo; peso più grande, prima del tetto."""
    C = D.covariate_dati(X, G)
    m = logit().fit(C, T)
    pr, cl = m.predict_proba(C), list(m.classes_)
    grezzo, pesato = [], []
    for t in S.TECNICHE:
        a, b = T == t, T == "T0"
        sd = np.sqrt((C[a].var(0) + C[b].var(0)) / 2)
        sd[sd == 0] = 1.0
        grezzo.append(np.abs(C[a].mean(0) - C[b].mean(0)) / sd)
        wa, wb = 1 / pr[a, cl.index(t)], 1 / pr[b, cl.index("T0")]
        pesato.append(np.abs(wa @ C[a] / wa.sum() - wb @ C[b] / wb.sum()) / sd)
    w = 1 / pr[np.arange(len(T)), [cl.index(t) for t in T]]
    return {"worst_smd": float(np.max(grezzo)), "worst_smd_pesato": float(np.max(pesato)),
            "prop_min": float(pr.min()), "prop_min_p1": float(np.percentile(pr.min(1), 1)),
            "quota_sotto_005": float(np.mean(pr.min(1) < 0.05)), "peso_max": float(w.max())}


def misure_persona(test, ds, oracolo) -> dict:
    """Misura in più: quanto spesso la tecnica migliore per la persona non è quella migliore per la situazione, e
    quanto perdono, contro la persona, il sistema che conosce la situazione vera e l'oracolo."""
    tau = np.array([c["tau"] for c in test])
    tp = np.array([c["tau_persona"] for c in test])
    piena, piena_p = np.c_[np.zeros(len(tau)), tau], np.c_[np.zeros(len(tp)), tp]
    sel = ("regret_norm", "regret_mid", "rpol")
    sit = misure(tau, test, ds, chiave="tau_persona")
    ora = misure(oracolo, test, ds, chiave="tau_persona")
    return {"migliore_diversa": float(np.mean(piena.argmax(1) != piena_p.argmax(1))),
            "situazione_vera": {k: sit[k] for k in sel}, "oracolo": {k: ora[k] for k in sel},
            "beneficio_ricevuto": {"situazione": float(piena.max(1).mean() / ds),
                                   "persona": float(piena_p[np.arange(len(tp)), piena.argmax(1)].mean() / ds)},
            "traguardo": {"situazione": float(piena.max(1).mean() / ds), "persona": float(piena_p.max(1).mean() / ds)}}


def unita_ds(cfg, liv, rng, estrazione, n: int = 2000) -> float:
    """1 DS: deviazione standard tra pazienti dell'indice di malessere (giovedì-domenica) nella settimana di
    baseline, con l'estrazione ideale."""
    d = []
    for _ in range(n):
        per = S.percorso(S.nuovo_paziente(rng, cfg), 0, 1.0, rng, cfg)
        cel, _ = estrazione.osserva(per, liv)
        d.append(S.malessere([cel[0][f"{v}s"] for v in S.STATI], cfg))
    return float(np.std(d))
