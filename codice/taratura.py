"""Taratura delle forze delle tecniche sulla meta-analisi di Cuijpers et al. (2021).

Per ogni tecnica t si cerca la forza s ≥ 0 per cui sei settimane sempre con t, contro sei settimane di solo colloquio
di supporto, danno le differenze standardizzate della meta-analisi sui sintomi depressivi (pazienti con depressione,
sola o con ansia) e su quelli ansiosi (pazienti con ansia, sola o con depressione). Gli obiettivi sono contro un
controllo attivo; None = nessuna stima contro un controllo attivo, quel numero non si usa. La scala è la deviazione
standard tra pazienti dei sintomi nella settimana di baseline; i due rami usano gli stessi numeri casuali.

Mondo di controllo: le tre tecniche identiche, tarate sulla media degli obiettivi sui sintomi depressivi.

    python -m codice.taratura      ricalcola le due tarature e le scrive in dati/taratura/
"""

from __future__ import annotations

import json

import numpy as np

from codice import mondi as MO
from codice import percorsi as PERCORSI
from codice import simulatore as S

OBIETTIVI = {"T1": (0.0, 0.11), "T2": (0.32, None), "T3": (0.41, None)}     # (sintomi depressivi, ansiosi)
POPOLAZIONI = {"dep": ("depressione", "dep_ansia"), "ans": ("ansia", "dep_ansia")}
QUOTA_BERSAGLIO = 1.0      # spinta sul bersaglio = quota × spinta sul malessere generale


def sintomi_depressivi(x) -> float:
    """Parte di umore ed energia sotto il livello normale."""
    return (max(0.0, 5.0 - x[0]) + max(0.0, 5.0 - x[1])) / 2


def sintomi_ansiosi(x) -> float:
    """Parte della tensione sopra il livello normale."""
    return max(0.0, x[2] - 5.0)


def _pazienti(cfg, quadri, n, seme):
    rng = np.random.default_rng(seme)
    out = []
    while len(out) < n:
        p = S.nuovo_paziente(rng, cfg)
        if p["quadro"] in quadri:
            out.append((p, int(rng.integers(1 << 31))))
    return out


def _inizio_fine(paz, seme, sed, cfg, sett=6):
    per = S.percorso(paz, sett, 0.0, np.random.default_rng(seme), cfg, seduta_fissa=sed)
    x0 = tuple(np.mean([g["x"][v] for g in per[0]["giorni"][3:]]) for v in S.STATI)
    x1 = tuple(np.mean([g["x"][v] for g in per[-1]["giorni"][3:]]) for v in S.STATI)
    return x0, x1


class Valutatore:
    """Effetto standardizzato di una tecnica sui sintomi, contro il solo colloquio, su pazienti fissati."""

    def __init__(self, cfg, n=500, seme=77):
        self.cfg = cfg
        self.paz = {k: _pazienti(cfg, q, n, seme + i) for i, (k, q) in enumerate(POPOLAZIONI.items())}
        self.base = {}
        for k, lst in self.paz.items():
            f = sintomi_depressivi if k == "dep" else sintomi_ansiosi
            ris = [_inizio_fine(p, s, "T0", cfg) for p, s in lst]
            self.base[k] = (np.std([f(x0) for x0, _ in ris]), np.mean([f(x1) for _, x1 in ris]))

    def effetti(self, t, a, b) -> np.ndarray:
        cfg = S.cfg_con(self.cfg)
        cfg["forza"] = {**cfg["forza"], t: (a, b)}
        out = []
        for k in ("dep", "ans"):
            f = sintomi_depressivi if k == "dep" else sintomi_ansiosi
            sd, m0 = self.base[k]
            m1 = np.mean([f(_inizio_fine(p, s, t, cfg)[1]) for p, s in self.paz[k]])
            out.append((m0 - m1) / sd)
        return np.array(out)


def tara(cfg, obiettivi=OBIETTIVI, n=500, quota=QUOTA_BERSAGLIO) -> dict:
    """Forza (a, b) di ogni tecnica: a sullo stato bersaglio, b sul malessere generale (umore su, tensione giù), con
    a = quota · s e b = s; s minimizza lo scarto quadratico dagli obiettivi."""
    from scipy.optimize import minimize_scalar
    val = Valutatore(cfg, n)
    forza = {}
    for t, obj in obiettivi.items():
        usa = np.array([o is not None for o in obj])
        mira = np.array([o if o is not None else 0.0 for o in obj])
        r = minimize_scalar(lambda s: float(np.sum(((val.effetti(t, quota * s, s) - mira)[usa]) ** 2)),
                            bounds=(0.0, 4.0), method="bounded", options={"xatol": 1e-3})
        a, b = quota * r.x, r.x
        forza[t] = (float(a), float(b))
        print(f"  {t}: a = {a:.3f}, b = {b:.3f} → effetti {np.round(val.effetti(t, a, b), 3)} (obiettivo {obj})",
              flush=True)
    return forza


def taratura_principale() -> dict:
    return tara(S.cfg_con(S.CONFIG, indicazioni=MO.INDICAZIONI), OBIETTIVI)


def taratura_controllo() -> dict:
    media = float(np.mean([o[0] for o in OBIETTIVI.values()]))
    s = tara(S.cfg_con(S.CONFIG, lontananza=MO.STESSA_DIPENDENZA), {"T1": (media, None)}, quota=0.0)["T1"]
    return {t: s for t in S.TECNICHE}


def main() -> None:
    PERCORSI.TARATURA.mkdir(parents=True, exist_ok=True)
    for nome, funzione in (("principale", taratura_principale), ("controllo", taratura_controllo)):
        print(f"mondo {nome}", flush=True)
        (PERCORSI.TARATURA / f"mondo_{nome}.json").write_text(json.dumps(funzione(), indent=1))


if __name__ == "__main__":
    main()
