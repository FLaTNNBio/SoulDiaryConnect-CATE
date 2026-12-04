"""Gli stimatori del CATE, la politica costante e l'oracolo.

Ogni stimatore riceve un dataset (dataset.genera) e i casi di prova, e restituisce per ogni caso l'effetto stimato di
T1, T2 e T3 rispetto al colloquio di supporto (matrice casi × 3). La tesi riporta i primi quattro; gli altri cinque
non cambiano le risposte alle domande di ricerca.

  s_learner            un solo modello dell'esito, con la tecnica tra gli ingressi (gradient boosting)
  t_learner            un modello dell'esito per ogni tecnica (gradient boosting)
  r_learner_lineare    residui dell'esito spiegati da quelli della tecnica, effetto lineare (EconML LinearDML)
  causal_forest        gli stessi residui, con una foresta di alberi (EconML CausalForestDML)
  s_learner_lineare    S-learner con una regressione lineare e le interazioni tecnica × covariate
  x_learner            X-learner (EconML)
  aipw                 stimatore doppiamente robusto lineare (EconML LinearDRLearner)
  per_profilo_pesato   effetto medio per profilo clinico, pesato con il propensity score
  per_profilo          effetto medio per profilo clinico, differenza delle medie (naive)

Modelli di appoggio: LightGBM per l'esito, regressione logistica multinomiale per il propensity score, con le stesse
impostazioni per tutti.
"""

from __future__ import annotations

import os
import warnings

os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from codice import dataset as D  # noqa: E402
from codice import simulatore as S  # noqa: E402

joblib.parallel_config(backend="threading")
warnings.filterwarnings("ignore")

METODI = ("s_learner_lineare", "s_learner", "t_learner", "x_learner", "r_learner_lineare", "causal_forest", "aipw",
          "per_profilo_pesato", "per_profilo")
PROP_MIN = 0.025          # tetto ai pesi: una probabilità stimata più bassa conta come 0,025
N_ORACOLO, DRAWS_ORACOLO = 10000, 20


def lgbm():
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=8, min_child_samples=20, verbose=-1)


def logit():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=2000)


# ---------------------------------------------------------------- S-learner lineare
def _disegno(X, G):
    I, K, F = X[:, D.SEDUTA], X[:, D.APPRESE], X[:, D.EVENTI]
    mod = D.covariate(G, X[:, D.PRIMA], F)
    return np.column_stack([np.ones(len(X)), K, mod]
                           + [I[:, j:j + 1] * np.column_stack([np.ones(len(X)), mod]) for j in range(3)])


def _righe_prova(test, tecnica):
    tG = np.array([c["profilo"] for c in test])
    I = np.column_stack([np.full(len(test), float(tecnica == t)) for t in S.TECNICHE])
    X = np.column_stack([np.array([c["prima"] for c in test]), I, np.array([c["apprese"] for c in test]),
                         np.array([c["eventi_prima"] for c in test])])
    return _disegno(X, tG)


def _s_learner_lineare(X, G, Y, test):
    b, *_ = np.linalg.lstsq(_disegno(X, G), Y, rcond=None)
    p0 = _righe_prova(test, "T0") @ b
    return np.column_stack([_righe_prova(test, t) @ b - p0 for t in S.TECNICHE])


# ---------------------------------------------------------------- effetto per profilo clinico
def _per_profilo(X, G, Y, T, test, pesato: bool):
    prima, K, F = X[:, D.PRIMA], X[:, D.APPRESE], X[:, D.EVENTI]
    tG = np.array([c["profilo"] for c in test])
    pr = classi = None
    if pesato:
        C = D.covariate(G, prima, F, K)
        m = logit().fit(C, T)
        pr, classi = m.predict_proba(C), list(m.classes_)
    tau = {}
    for g in set(G) | set(tG):
        mk = G == g
        if mk.sum() < 10:
            mk = np.ones(len(G), bool)

        def media(s):
            sel = mk & (T == s)
            if not sel.any():
                return 0.0
            if not pesato:
                return float(Y[sel].mean())
            w = 1 / np.clip(pr[sel, classi.index(s)], PROP_MIN, None)
            return float(np.sum(w * Y[sel]) / np.sum(w))
        tau[g] = [media(t) - media("T0") for t in S.TECNICHE]
    return np.array([tau[g] for g in tG])


# ---------------------------------------------------------------- tutti gli stimatori
def stima(metodo, X, G, Y, T, ids, test) -> np.ndarray:
    """Effetto stimato di T1, T2, T3 rispetto a T0 per ogni caso di prova."""
    if metodo == "s_learner_lineare":
        return _s_learner_lineare(X, G, Y, test)
    if metodo in ("per_profilo", "per_profilo_pesato"):
        return _per_profilo(X, G, Y, T, test, pesato=metodo == "per_profilo_pesato")
    C, Ct = D.covariate_dati(X, G), D.covariate_casi(test)
    if metodo == "s_learner":
        A = np.column_stack([T == t for t in S.TECNICHE]).astype(float)
        m = lgbm().fit(np.column_stack([C, A]), Y)

        def prevedi(a):
            return m.predict(np.column_stack([Ct, np.tile(a, (len(Ct), 1))]))
        base = prevedi(np.zeros(3))
        return np.column_stack([prevedi(np.eye(3)[j]) - base for j in range(3)])
    if metodo == "t_learner":
        mu = {s: lgbm().fit(C[T == s], Y[T == s]).predict(Ct) for s in S.SEDUTE}
        return np.column_stack([mu[t] - mu["T0"] for t in S.TECNICHE])
    if metodo == "x_learner":
        from econml.metalearners import XLearner
        est = XLearner(models=lgbm(), propensity_model=logit())
        est.fit(Y, T, X=C)
        return np.column_stack([np.ravel(est.effect(Ct, T0="T0", T1=t)) for t in S.TECNICHE])
    from econml.dml import CausalForestDML, LinearDML
    from econml.dr import LinearDRLearner
    kw = dict(model_y=lgbm(), model_t=logit(), discrete_treatment=True, cv=4, random_state=0)
    if metodo == "r_learner_lineare":
        est = LinearDML(**kw)
    elif metodo == "causal_forest":
        est = CausalForestDML(**kw, n_estimators=300, min_samples_leaf=10)
    elif metodo == "aipw":
        est = LinearDRLearner(model_propensity=logit(), model_regression=lgbm(), cv=4, random_state=0,
                              min_propensity=PROP_MIN)
    else:
        raise ValueError(metodo)
    est.fit(Y, T, X=D.covariate(G, X[:, D.PRIMA], X[:, D.EVENTI]), W=X[:, D.APPRESE], groups=ids)
    xt = D.covariate(np.array([c["profilo"] for c in test]), np.array([c["prima"] for c in test]),
                     np.array([c["eventi_prima"] for c in test]))
    return np.column_stack([est.effect(xt, T0="T0", T1=t) for t in S.TECNICHE])


# ---------------------------------------------------------------- termini di confronto
def ate_stimato(X, G, Y, T, pesato: bool) -> np.ndarray:
    """Effetto medio stimato di ogni tecnica (la politica costante dà a tutti quella con l'effetto più grande):
    differenza delle medie nel dataset randomizzato, medie pesate con il propensity score in quello osservazionale."""
    if not pesato:
        return np.array([Y[T == t].mean() - Y[T == "T0"].mean() for t in S.TECNICHE])
    C = D.covariate_dati(X, G)
    m = logit().fit(C, T)
    pr, cl = m.predict_proba(C), list(m.classes_)

    def media(s):
        w = 1 / np.clip(pr[T == s, cl.index(s)], PROP_MIN, None)
        return float(np.sum(w * Y[T == s]) / np.sum(w))
    return np.array([media(t) - media("T0") for t in S.TECNICHE])


def oracolo(cfg, liv, scala, test, rng, estrazione, p_caso=1.0) -> np.ndarray:
    """Il miglior sistema possibile con le sole informazioni del diario: gradient boosting degli effetti veri sulle
    covariate, su 10.000 casi nuovi letti nello stesso scenario."""
    casi = D.insieme_prova(cfg, liv, scala, rng, estrazione, n=N_ORACOLO, draws=DRAWS_ORACOLO, p_caso=p_caso)
    C, tau, Ct = D.covariate_casi(casi), np.array([c["tau"] for c in casi]), D.covariate_casi(test)
    return np.column_stack([lgbm().fit(C, tau[:, j]).predict(Ct) for j in range(3)])
