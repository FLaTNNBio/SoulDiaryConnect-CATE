"""Cartelle usate dal codice. Tutti i percorsi partono da qui."""

from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]

DATI = RADICE / "dati"
TARATURA = DATI / "taratura"
ISTRUZIONI = DATI / "istruzioni"
DIARI = DATI / "diari"
SCHEDE = DIARI / "schede"
TESTI = DIARI / "testi"
LETTURA = DIARI / "lettura"
PRIVATO = DIARI / ".privato"

RISULTATI = RADICE / "risultati"
CURVE = RISULTATI / "curve"
