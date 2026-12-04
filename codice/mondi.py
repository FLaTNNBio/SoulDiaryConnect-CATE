"""I due mondi simulati.

- principale: le tre tecniche con un esercizio hanno forze diverse, tarate sulla meta-analisi di Cuijpers et al.
  (2021), e piena efficacia solo con la loro indicazione clinica (la metà altrimenti);
- controllo: le tre tecniche sono identiche (stessa forza, stessa dipendenza dallo stato, nessuna indicazione), tarate
  sull'effetto medio delle tre. Serve a vedere se il sistema trova differenze che non ci sono.

Le forze tarate sono in dati/taratura/ (taratura.py le ricalcola).
"""

from __future__ import annotations

import json

from codice import percorsi as PERCORSI
from codice import simulatore as S

MONDI = ("principale", "controllo")
INDICAZIONI = {"pieno": 1.0, "altrimenti": 0.5, "ritiri_min": 2, "soglia_T": 1.25}
STESSA_DIPENDENZA = (1e9, 1.5)          # "lontananza" che rende il fattore uguale a 1 per tutti


def carica_taratura(nome: str) -> dict:
    forza = json.loads((PERCORSI.TARATURA / f"mondo_{nome}.json").read_text())
    return {t: tuple(v) for t, v in forza.items()}


def mondi() -> dict:
    return {"principale": S.cfg_con(S.CONFIG, indicazioni=INDICAZIONI, forza=carica_taratura("principale")),
            "controllo": S.cfg_con(S.CONFIG, forza=carica_taratura("controllo"), lontananza=STESSA_DIPENDENZA)}
