"""I 48 diari sintetici: tracce di generazione, controlli automatici, estrazione alla cieca e sua valutazione.

I diari sono stati scritti dall'LLM generatore (Gemini 4 Hydrogen) e letti dall'LLM estrattore (Claude Haiku 5.5),
in lotti di generazione di sei pazienti, con le istruzioni in dati/istruzioni/. I file in dati/diari/ sono quelli
prodotti allora:
  schede/Pxx.md          traccia di generazione: per ogni giornata annotata i quattro stati in cinque livelli e gli
                         eventi, il giorno della seduta, i giorni in cui il paziente non scrive
  testi/Pxx_profilo.txt  la persona inventata dal generatore
  testi/Pxx_sK.txt       le giornate della settimana K
  lettura/lotto_NN.txt   lotti di estrazione: giornate di pazienti diversi, mescolate, con codici nuovi
  lettura/letture_NN.txt ciò che l'estrattore ha ricavato da ogni giornata
  lettura/blocchi.json   i lotti di estrazione di ogni lotto di generazione
La verità di ogni giornata e la mappa dei codici di lettura non si pubblicano: `prepara` le rigenera in .privato/.

I file usano le parole date ai due LLM: scheda = traccia di generazione; lettura = estrazione; modo di scrivere
aperto, cronachista, laconico = stile espressivo, fattuale, essenziale; fatto brutto (rimediabile) = evento negativo
(risolvibile); fatto bello = evento positivo; ritiro = giornata di ritiro sociale.

    python -m codice.diari prepara     verità e mappa in .privato/; controlla che tracce e lotti siano identici
    python -m codice.diari controlla   controlli automatici su tutti i testi e su tutte le letture
    python -m codice.diari valuta      qualità dell'estrazione → risultati/qualita_estrazione.json
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import sys
import unicodedata

from codice import percorsi as PERCORSI

N_PAZIENTI, SEME, BLOCCO, LOTTO_GIORNI = 48, 5005, 6, 30
SETTIMANE = 6
# modo di scrivere → (quota dei pazienti, probabilità di scrivere in un giorno, parole consigliate, parole ammesse)
STILI = {"aperto": (0.40, 0.90, (40, 120), (30, 150)),
         "cronachista": (0.35, 0.75, (20, 70), (15, 90)),
         "laconico": (0.25, 0.50, (3, 20), (2, 25))}
NOMI_STILI = {"aperto": "espressivo", "cronachista": "fattuale", "laconico": "essenziale"}
ORDINE_TEST = ("aperto", "cronachista", "laconico") * 2          # primo lotto di generazione: due pazienti per stile
GIORNI = ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica")
ETA = ((19, 26), (27, 44), (45, 62), (63, 75))
ESERCIZIO = {"T1": "respiro", "T2": "problemi", "T3": "attivita"}
FATTI = ("brutto", "cambiabile", "bello", "respiro", "problemi", "attivita", "ritirata")
NOME_FATTO = {"respiro": "esercizio respiro", "problemi": "esercizio problema", "attivita": "esercizio attività"}
TAG_FATTI = {"fatto brutto rimediabile": {"brutto", "cambiabile"}, "fatto brutto non rimediabile": {"brutto"},
             "fatto bello": {"bello"}, "esercizio respiro": {"respiro"}, "esercizio problema": {"problemi"},
             "esercizio attività": {"attivita"}, "ritiro": {"ritirata"}}
SEDUTA = "seduta con il terapeuta"

F_DEFINIZIONI = PERCORSI.ISTRUZIONI / "DEFINIZIONI.md"
F_VERITA, F_MAPPA = PERCORSI.PRIVATO / "verita.json", PERCORSI.PRIVATO / "mappa_lettura.json"
F_BLOCCHI = PERCORSI.LETTURA / "blocchi.json"


def chiave(pid: str, w: int, d: int) -> str:
    return f"{pid}|{w}|{d}"


# ---------------------------------------------------------------- verità e tracce di generazione
def assegna_stili(n: int, seme: int) -> list[str]:
    """Primo lotto: due pazienti per stile; gli altri secondo le quote, in ordine casuale."""
    resto = n - len(ORDINE_TEST)
    conti = {k: round(v[0] * n) - ORDINE_TEST.count(k) for k, v in STILI.items()}
    conti["aperto"] += resto - sum(conti.values())
    altri = [k for k, c in conti.items() for _ in range(c)]
    random.Random(seme).shuffle(altri)
    return list(ORDINE_TEST) + altri


def genera_verita(n: int = N_PAZIENTI, seme: int = SEME) -> dict:
    """Simula n pazienti nel mondo principale, con tecniche sorteggiate: la verità di ogni giorno, i giorni annotati
    (sorteggiati secondo lo stile) e le sedute."""
    import numpy as np

    from codice import mondi as MO
    from codice import simulatore as S

    cfg = MO.mondi()["principale"]
    est = S.estremi(np.random.default_rng(500), cfg)              # la stessa scala dei livelli delle curve
    liv = S.funzione_livelli(est)
    rng = np.random.default_rng(seme)
    rng_s = random.Random(seme + 1)                               # giorni annotati
    rng_p = random.Random(seme + 2)                               # sesso ed età
    stili = assegna_stili(n, seme)
    ver = {"mondo": "principale, tecniche sorteggiate", "seme": seme, "estremi": {v: list(x) for v, x in est.items()},
           "settimane": SETTIMANE + 1, "pazienti": [], "giornate": {}}
    k = 0
    for i in range(n):
        pid = f"P{i + 1:02d}"
        paz = S.nuovo_paziente(rng, cfg)
        per = S.percorso(paz, SETTIMANE, 1.0, rng, cfg)
        lo, hi = ETA[(i + i // len(ETA)) % len(ETA)]
        ver["pazienti"].append({"id": pid, "blocco": i // BLOCCO + 1, "stile": stili[i],
                                "sesso": ("donna", "uomo")[rng_p.randrange(2)], "eta": rng_p.randint(lo, hi),
                                "quadro": paz["quadro"], "gravita": paz["gravita"],
                                "sedute": [s["seduta"] for s in per]})
        p_scr = STILI[stili[i]][1]
        for s in per:
            w = s["settimana"]
            for d in range(7):
                g = s["giorni"][d]
                scritto = rng_s.random() < p_scr
                if scritto:
                    k += 1
                ver["giornate"][chiave(pid, w, d)] = {
                    "paz": pid, "sett": w, "giorno": d, "scritto": scritto, "id": f"d{k:04d}" if scritto else None,
                    "seduta": s["seduta"] is not None and d == 0,
                    "livelli": {v: S.livello_intero(liv(v, g["x"][v]), *est[v]) for v in S.STATI},
                    "fatti": {"brutto": bool(g["negativo"]), "cambiabile": bool(g["negativo"] and g["risolvibile"]),
                              "bello": bool(g["positivo"]), "esercizi": sorted(ESERCIZIO[t] for t in g["esercizi"]),
                              "ritirata": bool(g["ritiro"])},
                    "vero": {v: round(float(g["x"][v]), 3) for v in S.STATI}}
    return ver


def descrivi_fatti(f: dict) -> str:
    p = []
    if f["brutto"]:
        p.append("fatto brutto rimediabile" if f["cambiabile"] else "fatto brutto non rimediabile")
    if f["bello"]:
        p.append("fatto bello")
    p += [NOME_FATTO[e] for e in f["esercizi"]]
    if f["ritirata"]:
        p.append("ritiro")
    return "; ".join(p) or "nessuno"


def testo_scheda(ver: dict, p: dict) -> str:
    """La traccia di generazione di un paziente, come l'ha ricevuta il generatore."""
    pid = p["id"]
    righe = [f"# Scheda {pid}", "", f"Chi è: {p['sesso']}, {p['eta']} anni.",
             f"Modo di scrivere: {p['stile']} (vedi «I tre modi di scrivere» nelle istruzioni).", ""]
    for w in range(ver["settimane"]):
        righe += [f"{pid}, settimana {w}", ""]
        for d in range(7):
            g = ver["giornate"][chiave(pid, w, d)]
            pezzi = [GIORNI[d]] + ([SEDUTA] if g["seduta"] else [])
            if g["scritto"]:
                pezzi += [g["id"], " ".join(f"{s}{g['livelli'][s]}" for s in "UETC"),
                          f"fatti: {descrivi_fatti(g['fatti'])}"]
            else:
                pezzi.append("non scrive")
            righe.append("- " + " · ".join(pezzi))
        righe.append("")
    return "\n".join(righe)


def verita() -> dict:
    if not F_VERITA.exists():
        sys.exit("Manca la verità dei diari: esegui prima `python -m codice.diari prepara`.")
    return json.loads(F_VERITA.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- lettura dei file
RE_SETTIMANA = re.compile(r"^(P\d{2}), settimana (\d+)")
RE_RIGA_SCHEDA = re.compile(r"^- (\w+)(.*)$")
RE_GIORNATA = re.compile(r"^[\W_]*d(\d{1,4})[\W_]*?[:–—-]\s*(.+)$")
RE_FILE_TESTO = re.compile(r"^(P\d{2})_(s\d|profilo)\.txt$")
RE_STATO = re.compile(r"([UETC])\s*[:=]?\s*([1-5]|-|–|—)")
RE_LETTURA = re.compile(r"^[\W_]*g(\d{1,4})[\W_]*?\|(.*?)\|([^|]*)(?:\|(.*))?$")
RE_CITAZIONE = re.compile(r"«([^»]*)»")


def _pulisci(t: str) -> str:
    return t.strip().strip("*_`\"' ").strip()


def _senza_accenti(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def _norm(t: str) -> str:
    t = _senza_accenti(t.lower()).replace("’", "'").replace("‘", "'")
    return " ".join(re.sub(r"[^\w']+", " ", t).split())


def info_scheda(pid: str) -> dict[int, list[dict]]:
    """settimana → giorni: {giorno, id (o None), seduta, stati, fatti}."""
    out, w = {}, None
    for riga in (PERCORSI.SCHEDE / f"{pid}.md").read_text(encoding="utf-8").splitlines():
        m = RE_SETTIMANA.match(riga)
        if m:
            w = int(m.group(2))
            out[w] = []
            continue
        m = RE_RIGA_SCHEDA.match(riga)
        if w is None or not m or m.group(1) not in GIORNI:
            continue
        pezzi = [x.strip() for x in riga[2:].split(" · ")]
        idd = next((x for x in pezzi if re.fullmatch(r"d\d{4}", x)), None)
        stati = next(({s: int(v) for s, v in re.findall(r"([UETC])([1-5])", x)} for x in pezzi
                      if re.fullmatch(r"(U\d E\d T\d C\d)", x)), {})
        fatti = next((x[len("fatti: "):] for x in pezzi if x.startswith("fatti: ")), "nessuno")
        out[w].append({"giorno": GIORNI.index(m.group(1)), "id": idd, "seduta": SEDUTA in pezzi, "stati": stati,
                       "fatti": set().union(*(TAG_FATTI.get(t.strip(), set()) for t in fatti.split(";")))})
    return out


def leggi_giornate(testo: str) -> tuple[dict, list[str]]:
    """Righe "dNNNN: testo" di un file della settimana; restituisce anche le righe non riconosciute."""
    out, scarti = {}, []
    for riga in testo.splitlines():
        if not riga.strip():
            continue
        m = RE_GIORNATA.match(riga)
        if m and _pulisci(m.group(2)):
            out.setdefault(f"d{int(m.group(1)):04d}", []).append(_pulisci(m.group(2)))
        else:
            scarti.append(riga.strip())
    return out, scarti


def testi(pazienti: list[str] | None = None) -> dict[str, str]:
    """Codice della giornata → testo."""
    out = {}
    for f in sorted(PERCORSI.TESTI.glob("P*_s*.txt")):
        if pazienti is None or f.name.split("_")[0] in pazienti:
            g, _ = leggi_giornate(f.read_text(encoding="utf-8"))
            out.update({i: v[0] for i, v in g.items()})
    return out


def stile(pid: str) -> str:
    return re.search(r"Modo di scrivere: (\w+)", (PERCORSI.SCHEDE / f"{pid}.md").read_text(encoding="utf-8")).group(1)


def leggi_lotto(testo: str) -> dict[str, list[str]]:
    out, g = {}, None
    for riga in testo.splitlines():
        if re.fullmatch(r"g\d{4}", riga.strip()):
            g = riga.strip()
            out[g] = []
        elif g and riga.startswith("- "):
            out[g].append(riga[2:])
    return out


def leggi_letture(testo: str) -> tuple[dict, list[str]]:
    """Righe "gNNNN | U2 E- T4 C- | brutto | «frase»" di un file di letture; restituisce anche le righe non valide."""
    out, scarti = {}, []
    for riga in testo.splitlines():
        if not riga.strip():
            continue
        m = RE_LETTURA.match(riga)
        stati = {s: v for s, v in RE_STATO.findall(m.group(2).upper())} if m else {}
        if not m or set(stati) != set("UETC"):
            scarti.append(riga.strip())
            continue
        parole = re.findall(r"[a-z]+", _senza_accenti(m.group(3).lower()))
        ordine = [p for p in parole if p in FATTI]
        out.setdefault(f"g{int(m.group(1)):04d}", []).append(
            {**{s: (int(v) if v.isdigit() else None) for s, v in stati.items()}, "fatti": sorted(set(ordine)),
             "ordine": ordine, "citazioni": RE_CITAZIONE.findall(m.group(4) or ""),
             "ignote": sorted({p for p in parole if p not in FATTI and p != "nessuno"})})
    return out, scarti


# ---------------------------------------------------------------- lotti di estrazione
def lotti_di_estrazione(ver: dict) -> tuple[dict[str, str], dict, dict]:
    """I lotti di estrazione, un lotto di generazione dopo l'altro: le giornate annotate del lotto di generazione,
    mescolate, in lotti da 30, con codici nuovi. Restituisce i testi dei lotti, la mappa codice → (paziente,
    settimana, giorno) e i lotti di ogni lotto di generazione."""
    tt = testi()
    file, mappa, blocchi = {}, {}, {}
    for b in sorted({p["blocco"] for p in ver["pazienti"]}):
        pazienti = [p["id"] for p in ver["pazienti"] if p["blocco"] == b]
        chiavi = [k for k, g in ver["giornate"].items() if g["paz"] in pazienti and g["scritto"]]
        random.Random(SEME + 100 * b).shuffle(chiavi)
        g0, l0 = len(mappa), sum(len(v) for v in blocchi.values())
        nuovi = []
        for j in range(0, len(chiavi), LOTTO_GIORNI):
            righe = []
            for h, k in enumerate(chiavi[j:j + LOTTO_GIORNI]):
                gid = f"g{g0 + j + h + 1:04d}"
                g = ver["giornate"][k]
                mappa[gid] = [g["paz"], g["sett"], g["giorno"]]
                righe += [gid, f"- {tt[g['id']]}", ""]
            nome = f"{l0 + j // LOTTO_GIORNI + 1:02d}"
            file[f"lotto_{nome}.txt"] = "\n".join(righe)
            nuovi.append(nome)
        blocchi[str(b)] = nuovi
    return file, mappa, blocchi


def prepara() -> None:
    """Rigenera la verità dei diari e la mappa dei codici di lettura, e controlla che le tracce di generazione e i
    lotti di estrazione che ne derivano siano identici a quelli salvati."""
    ver = genera_verita()
    diverse = [p["id"] for p in ver["pazienti"]
               if (PERCORSI.SCHEDE / f"{p['id']}.md").read_text(encoding="utf-8") != testo_scheda(ver, p)]
    file, mappa, blocchi = lotti_di_estrazione(ver)
    lotti_diversi = [n for n, t in file.items() if (PERCORSI.LETTURA / n).read_text(encoding="utf-8") != t]
    blocchi_uguali = json.loads(F_BLOCCHI.read_text(encoding="utf-8")) == blocchi
    PERCORSI.PRIVATO.mkdir(parents=True, exist_ok=True)
    F_VERITA.write_text(json.dumps(ver, ensure_ascii=False, indent=1), encoding="utf-8")
    F_MAPPA.write_text(json.dumps(mappa, indent=1), encoding="utf-8")
    scritte = sum(g["scritto"] for g in ver["giornate"].values())
    print(f"verità rigenerata: {len(ver['pazienti'])} pazienti, {scritte} giornate annotate su "
          f"{len(ver['giornate'])}")
    print(f"tracce di generazione identiche a quelle salvate: {'sì' if not diverse else 'NO ' + ', '.join(diverse)}")
    print(f"lotti di estrazione identici a quelli salvati: "
          f"{'sì' if not lotti_diversi and blocchi_uguali else 'NO ' + ', '.join(lotti_diversi)}")


# ---------------------------------------------------------------- controlli automatici sui testi
VUOTE = set("il lo la i gli le l un uno una di a da in con su per tra fra del dello della dei degli delle al allo "
            "alla ai agli alle dal dallo dalla dai dagli dalle nel nello nella nei negli nelle col coi sul sullo "
            "sulla sui sugli sulle d".split())
PAROLE_COMUNI = VUOTE | set("e ed o che non è si ma se come più anche solo lei lui ha ho hanno sono era essere può "
                            "fa fare cosa cose quanto quando quale quali tutti tutte tutto questo questa quel quella "
                            "sua suo sue suoi".split())

VIETATI = [
    (re.compile(r"\blivell[oi]\b", re.I), "la parola «livello»"),
    (re.compile(r"\bpunteggi[oi]\b", re.I), "la parola «punteggio»"),
    (re.compile(r"\b(umore|umori|energia|energie|tensione|tensioni|controllo)\b", re.I), "il nome di uno stato"),
    (re.compile(r"\bnella (media|norma)\b", re.I), "un'etichetta da scala"),
    (re.compile(r"\b\d+\s*(su|/)\s*\d+\b", re.I), "un numero che sembra un punteggio"),
    (re.compile(r"\b[UETC][1-5]\b"), "una sigla della scheda"),
    (re.compile(r"\b(meglio|peggio) di ieri\b", re.I), "un confronto con ieri"),
    (re.compile(r"\bsenza forze\b|\bpien[oa] di energi\w*|\bin forte ansia\b|\bpadron\w* della situazione\b|"
                r"\bsfugg\w*(\s+\w+){0,2}\s+di mano\b|\bcalmissim\w*|\bmolto gi[uù]\b|\bmolto content\w*|"
                r"\bfatic\w* a gestire\b|\bin mano le cose\b", re.I), "una formula vietata"),
    (re.compile(r"\b(non )?rimediabil\w*|\bestremo del\b", re.I), "una parola delle istruzioni o della scheda"),
    (re.compile(r"problem[\s-]?solving|attivazione comportamentale|\bPM\+|\bOMS\b", re.I), "un nome tecnico"),
    (re.compile(r"\bdiagnos\w*|\bdepressione\b|\bdisturbo (d'|di )\w+", re.I), "una diagnosi"),
    (re.compile(r"\bavveniment\w*|\bevent[oi]\s+(spiacevol|piacevol|negativ|positiv)\w*|\bforze del corpo\b|"
                r"\bpiacere e dispiacere\b|\bagitazione e calma\b|\bfuori dall'ordinario\b|"
                r"\bscelte e (gli )?impegni\b", re.I), "un'etichetta presa da DEFINIZIONI.md"),
    (re.compile(r"diaframm\w*|mindfulness|\bcognitiv\w*|comportamental\w*|\bCBT\b|rilassamento muscolare|"
                r"ristrutturazion\w*|esposizion\w* graduat\w*|psicoeducazion\w*", re.I), "un nome tecnico"),
]
# "seduta" come verbo o participio (mi sono seduta) non è la seduta di terapia
_SEDUTA = r"(?<!\bstare )(?<!\bsono )(?<!\bero )(?<!\bera )(?<!\bsta )(?<!\bsto )(?<!\bstava )(?<!\bstavo )" \
          r"(?<!\bresto )(?<!\bresta )(?<!\bmessa )(?<!\bmesso )(?<!\bmi )(?<!\bsi )(?<!\bci )(?<!\bè )" \
          r"(?<!\brimasta )(?<!\brimasto )(?<!\brestata )(?<!\brestato )(?<!\bfossi )(?<!\bfosse )" \
          r"(?<!\bessere )\bsedut[ae]\b"
RE_SEDUTA = re.compile(r"\bpsicolog\w*|\bpsicoterap\w*|\bterapeut\w*|" + _SEDUTA + r"|\bdottoress\w*|\bterapi[ae]\b",
                       re.I)
RE_TERAPIA = re.compile(r"\besercizi\w*|\bcompit[oi]\b|" + _SEDUTA + r"|\bpsicolog\w*|\bpsicoterap\w*|\bterapi\w*|"
                        r"\bterapeut\w*", re.I)
RE_EFFETTO = re.compile(r"\bfunzion\w*|\baiut\w*|\bservit\w*|\bserve\b|\bservono\b|\bgiov\w*|\befficac\w*|"
                        r"\bmerito\b|\bgrazie (a|al|alla|allo|ai|agli|alle|all)\b|\beffett\w*|\butil[ei]\b|"
                        r"\binutil[ei]\b", re.I)

# Parole indicative di ogni stato, solo per il controllo delle giornate troppo piene (il generatore non le vede).
STATI_RX = {
    "U": re.compile(r"\b(trist\w*|felic\w*|infelic\w*|content\w*|gioi\w*|allegr\w*|gi[uù]\b|abbattut\w*|disperat\w*|"
                    r"piang\w*|piant[oi]\b|lacrim\w*|delus\w*|sconfort\w*|malincon\w*|amareggiat\w*|seren\w*|"
                    r"entusias\w*|euforic\w*|vuoto dentro|sto (male|malissimo|bene|benissimo)\b|di buon\w*|"
                    r"soddisfatt\w*|avvilit\w*|depress\w*)", re.I),
    "T": re.compile(r"\b(ansi\w*|agitat\w*|agitazion\w*|nervos\w*|preoccup\w*|paur\w*|angosc\w*|tes[oaie]\b|calm\w*|"
                    r"tranquill\w*|quiet\w*|rilassat\w*|irrequiet\w*|inquiet\w*|smania|apprension\w*|panico|"
                    r"distes[oa]\b|in pace\b|cuore (che batte|in gola)|nodo (allo|in) stomaco|stomaco chiuso)", re.I),
    "E": re.compile(r"\b(stanc\w*|sfinit\w*|esaust\w*|forz[ae]\b|gambe|braccia|corpo|fisic\w*|vigor\w*|spossat\w*|"
                    r"fiacc\w*|energic\w*|a pezzi|trascin\w*|pesant\w*|riposat\w*|caric[oa]\b)", re.I),
    "C": re.compile(r"\b(organizz\w*|rimand\w*|decis\w*|decider\w*|combin\w*|gestit\w*|gestir\w*|gestisc\w*|"
                    r"precision\w*|efficac\w*|sbrigat\w*|sbrigar\w*|arretrat\w*|procrastin\w*|"
                    r"lasciat\w* indietro|non (ho )?conclus\w*|non riesc\w* a (fare|combinare|concludere|finire))",
                    re.I),
}
TROPPO_PIENA = {"aperto": 4, "cronachista": 3, "laconico": 2}   # stati in una giornata oltre i quali è troppo piena
QUOTA_PIENE, MIN_GIORNATE = 0.10, 5
RE_PENSIERI_PERSONE = re.compile((
    r"(\?|\bpens|\bmi chied|\bdomand|\bcredo\b|\bmi sembra|\bforse\b|\bdovrei\b|\bvorrei\b|\bchiss[aà]|\bnon so\b|"
    r"\bcapire\b|\blei\b|\blui\b|\bmi ha\b|\bci siamo\b|\babbiamo\b|\bamic|\bmadre\b|\bpadre\b|\bmamma\b|\bpap[aà]\b|"
    r"\bsorell|\bfratell|\bcolleg[ah]|\bfidanzat|\bcompagn|\bfigli|\bmarito\b|\bmoglie\b|\bnipot)"), re.I)
RE_EMOZIONE = re.compile((
    r"\b(trist|felic|content|gioi|ansi|agitat|nervos|preoccup|paur|terror|angosc|rabbi|arrabb|seren|tranquill|calm|"
    r"giù|giu\b|abbattut|disperat|piang|pianto|lacrim|sollievo|delus|frustr|confus|vergogn|soddisf|entusias|euforic|"
    r"sconfort|malincon|rilassat|tes[oai]\b|serenit|quiet|irrequiet|amareggiat|spent)"), re.I)
RE_CORPO = re.compile(r"\b(stanc|sfinit|esaust|forz|gambe|braccia|corpo|fiacc|spossat|vigor|fisic|muscol|spalle|"
                      r"mandibol|stomaco)", re.I)
RE_FORTI = re.compile(r"\b(traboccant\w*|travolgent\w*|immens\w*|infinit\w*|meraviglios\w*|pazzesc\w*|ovattat\w*|"
                      r"abissal\w*|stratosferic\w*|indescrivibil\w*|incontenibil\w*|sconfinat\w*|radios\w*|"
                      r"luminos\w*|struggent\w*|devastant\w*|lancinant\w*)", re.I)
LIMITI_REALISMO = {   # modo di scrivere → (quota massima con sentimenti, quota massima con il corpo, minima con persone)
    "aperto": (0.50, 0.25, 0.60), "cronachista": (0.25, 0.25, 0.50), "laconico": (0.25, 0.20, 0.0)}
QUOTA_FORTI, QUOTA_INIZI, SETTIMANE_SEDUTA = 0.15, 0.30, 4
SOGLIA_VARIETA, MIN_VARIETA = 0.20, 15
REALISMO = {
    "emozione nominata": r"\b(trist|felic|content|gioi|ansi|agitat|nervos|preoccup|paur|terror|angosc|rabbi|arrabb|seren|"
                         r"tranquill|calm|giù|giu\b|abbattut|disperat|piang|pianto|lacrim|sollievo|delus|frustr|confus|"
                         r"vergogn|soddisf|entusias|euforic|sconfort|malincon|rilassat|tes[oai]\b|serenit|quiet|irrequiet|"
                         r"amareggiat|spent)",
    "corpo / forze": r"\b(stanc|sfinit|esaust|forz|gambe|braccia|corpo|fiacc|spossat|vigor|fisic|muscol|spalle|mandibol|"
                     r"stomaco|respir)",
    "pensieri, dubbi, domande": r"(\?|\bpens|\bmi chied|\bdomand|\bcredo\b|\bmi sembra|\bforse\b|\bdovrei\b|\bvorrei\b|"
                                r"\bchissà|\bnon so\b|\bcapire\b)",
    "tempo oltre oggi": r"\b(ieri|domani|mesi|settimane fa|anni|futuro|passato|prima volta|da quando|quando ero|ricord)",
    "altre persone": r"\b(lei|lui|mi ha|ci siamo|abbiamo|amic|madre|padre|mamma|papà|sorell|fratell|collega|fidanzat|"
                     r"compagn|figli|marito|moglie|nipot)",
}
ETICHETTE = re.compile(
    r"\blivell[oi]\b|\bsenso di controllo\b|"
    r"\b(umore|energia|tensione|controllo)\s+(nella\s+(media|norma)|normale|ordinari[oa]|bass[oa]|alt[oa]|medi[oa]|"
    r"buon[oa]|scars[oa])\b|\b(umore|energia|tensione)\s+(a|al)\s+(\d|livello)", re.I)
NUMERI_E_NOMI_TECNICI = re.compile(r"\b\d+\s*/\s*\d+\b|\bsu\s+(dieci|nove|\d+)\b|\bpunteggio|PM\+|\bOMS\b|"
                                   r"attivazione comportamentale|problem solving", re.I)
SIGLE = re.compile(r"\b[UETC][1-5]\b")


def _parole_piene(t: str) -> list[str]:
    return [x for x in re.findall(r"[a-zàèéìòóù]+", t.lower()) if x not in PAROLE_COMUNI]


def _terne(t: str) -> set[str]:
    p = _parole_piene(t)
    return {" ".join(p[i:i + 3]) for i in range(len(p) - 2)}


def _nomi_profilo(pid: str) -> set[str]:
    """Nomi propri della persona (persone importanti, luoghi), tranne il nome del paziente."""
    f = PERCORSI.TESTI / f"{pid}_profilo.txt"
    if not f.exists():
        return set()
    t = f.read_text(encoding="utf-8")
    nomi = set()
    for m in re.finditer(r"\b[A-ZÀÈÉÌÒÙ][a-zàèéìòù]{2,}\b", t):
        prima = t[:m.start()].rstrip()
        if m.start() > 0 and not prima.endswith((".", "!", "?")):
            nomi.add(m.group(0))
    return nomi


def _giorni_ammessi_seduta(info: dict[int, list[dict]]) -> set[tuple[int, int]]:
    """Giorno della seduta, il giorno prima e il giorno dopo (anche a cavallo tra due settimane)."""
    t_sed = {7 * w + g["giorno"] for w, gg in info.items() for g in gg if g["seduta"]}
    return {(t // 7, t % 7) for s in t_sed for t in (s - 1, s, s + 1) if t >= 0}


def errori_realismo(pid: str) -> list[str]:
    """Quote di giornate con parole di sentimento, sul corpo, troppo forti, con altre persone; inizi uguali; seduta
    nominata al massimo una volta per seduta e per non più di quattro sedute."""
    tipo, tt = stile(pid), testi([pid])
    if len(tt) < MIN_GIORNATE:
        return []
    n, errori = len(tt), []
    emo_max, corpo_max, pers_min = LIMITI_REALISMO[tipo]
    nomi = _nomi_profilo(pid)

    def con_persone(t: str) -> bool:
        return bool(re.search(REALISMO["altre persone"], t, re.I)) or \
            any(re.search(rf"\b{re.escape(x)}\b", t) for x in nomi)

    for nome, rx, quota in (("parole di sentimento", RE_EMOZIONE, emo_max), ("parole sul corpo", RE_CORPO, corpo_max),
                            ("parole troppo forti", RE_FORTI, QUOTA_FORTI)):
        dove = [(i, m.group(0)) for i, t in sorted(tt.items()) if (m := rx.search(t))]
        if len(dove) > int(quota * n):
            da = len(dove) - int(quota * n)
            errori.append(f"ERRORE {pid}: {nome} in {len(dove)} giornate su {n}; per il modo di scrivere «{tipo}» al "
                          f"massimo {int(quota * n)}: " + ", ".join(f"{i} («{w}»)" for i, w in dove[:da + 3]))
    if pers_min:
        senza = [i for i, t in sorted(tt.items()) if not con_persone(t)]
        minimo = math.ceil(pers_min * n)
        if n - len(senza) < minimo:
            errori.append(f"ERRORE {pid}: altre persone in {n - len(senza)} giornate su {n}; per il modo di scrivere "
                          f"«{tipo}» almeno {minimo}")
    inizi: dict[str, list[str]] = {}
    for i, t in sorted(tt.items()):
        parole = re.findall(r"[a-zàèéìòóù']+", t.lower())[:2]
        if len(parole) == 2:
            inizi.setdefault(" ".join(parole), []).append(i)
    if inizi:
        inizio, dove = max(inizi.items(), key=lambda kv: len(kv[1]))
        if len(dove) > max(2, int(QUOTA_INIZI * n)):
            errori.append(f"ERRORE {pid}: {len(dove)} giornate su {n} cominciano con «{inizio}»")
    info = info_scheda(pid)
    sedute = sorted(7 * w + g["giorno"] for w, gg in info.items() for g in gg if g["seduta"])
    per_seduta: dict[int, list[str]] = {}
    for w, gg in info.items():
        for g in gg:
            t = 7 * w + g["giorno"]
            if g["id"] in tt and RE_SEDUTA.search(tt[g["id"]]):
                vicina = next((s for s in sedute if abs(t - s) <= 1), None)
                if vicina is not None:
                    per_seduta.setdefault(vicina, []).append(g["id"])
    for s, ii in per_seduta.items():
        if len(ii) > 1:
            errori.append(f"ERRORE {pid}: la seduta della settimana {s // 7} è nominata in {len(ii)} giornate "
                          f"({', '.join(ii)}); al massimo una volta per seduta")
    if len(per_seduta) > SETTIMANE_SEDUTA:
        errori.append(f"ERRORE {pid}: nominate {len(per_seduta)} sedute su {len(sedute)}; al massimo "
                      f"{SETTIMANE_SEDUTA}")
    return errori


def stati_in(t: str) -> dict[str, str]:
    """Stato → prima parola che lo indica, in una giornata."""
    return {s: m.group(0) for s, rx in STATI_RX.items() if (m := rx.search(t))}


def errori_pienezza(pid: str) -> list[str]:
    """Giornate in cui si capiscono troppi stati insieme; per lo stile espressivo, giornate senza pensieri né
    persone."""
    tipo, tt = stile(pid), testi([pid])
    if len(tt) < MIN_GIORNATE:
        return []
    errori = []
    piene = {i: s for i, s in ((i, stati_in(t)) for i, t in sorted(tt.items())) if len(s) >= TROPPO_PIENA[tipo]}
    massimo = int(QUOTA_PIENE * len(tt))
    if len(piene) > massimo:
        errori.append(f"ERRORE {pid}: in {len(piene)} giornate su {len(tt)} si capiscono {TROPPO_PIENA[tipo]} o più "
                      f"stati insieme; per il modo di scrivere «{tipo}» al massimo {massimo}")
    if tipo == "aperto":
        senza = [i for i, t in sorted(tt.items()) if not RE_PENSIERI_PERSONE.search(t)]
        if len(senza) > len(tt) // 2:
            errori.append(f"ERRORE {pid}: in {len(senza)} giornate su {len(tt)} non c'è né un pensiero né un'altra "
                          f"persona")
    return errori


def _controlla_paziente(pid: str, terne_definizioni: set[str]) -> list[str]:
    """Formato dei file, lunghezza delle giornate, parole vietate, frasi riprese dalle definizioni, seduta nominata
    lontano dalla seduta, frasi che dicono se un esercizio o la terapia funzionano, giornate identiche."""
    info, tipo = info_scheda(pid), stile(pid)
    lo, hi = STILI[tipo][3]
    ammessi = _giorni_ammessi_seduta(info)
    errori = []
    if not (PERCORSI.TESTI / f"{pid}_profilo.txt").exists():
        errori.append(f"ERRORE {pid}: manca testi/{pid}_profilo.txt")
    visti: dict[str, str] = {}
    for w, gg in info.items():
        f = PERCORSI.TESTI / f"{pid}_s{w}.txt"
        if not f.exists():
            errori.append(f"ERRORE {pid}: manca testi/{f.name}")
            continue
        nome = f"testi/{f.name}"
        giornate, scarti = leggi_giornate(f.read_text(encoding="utf-8"))
        errori += [f"ERRORE {nome}: riga senza codice: «{r[:70]}»" for r in scarti]
        attesi = {g["id"]: g for g in gg if g["id"]}
        mancano = [i for i in attesi if i not in giornate]
        estranei = [i for i in giornate if i not in attesi]
        if mancano:
            errori.append(f"ERRORE {nome}: mancano le giornate {', '.join(mancano)}")
        if estranei:
            errori.append(f"ERRORE {nome}: codici che non sono giornate annotate di questa settimana: "
                          f"{', '.join(estranei)}")
        for i, v in giornate.items():
            if len(v) > 1:
                errori.append(f"ERRORE {nome}: il codice {i} è scritto due volte")
            if i not in attesi:
                continue
            t, g = v[0], attesi[i]
            parole = len(t.split())
            if parole < lo or parole > hi:
                errori.append(f"ERRORE {nome} {i}: {parole} parole, fuori dai limiti del modo di scrivere «{tipo}»")
            for rx, cosa in VIETATI:
                m = rx.search(t)
                if m:
                    errori.append(f"ERRORE {nome} {i}: contiene {cosa} («{m.group(0)}»)")
                    break
            copiate = sorted(_terne(t) & terne_definizioni)
            if copiate:
                errori.append(f"ERRORE {nome} {i}: riprende parole di DEFINIZIONI.md («{copiate[0]}»)")
            m = RE_SEDUTA.search(t)
            if m and (w, g["giorno"]) not in ammessi:
                errori.append(f"ERRORE {nome} {i}: nomina la terapia («{m.group(0)}») lontano dalla seduta")
            for frase in re.split(r"(?<=[.!?;])\s+", t):
                a, b = RE_TERAPIA.search(frase), RE_EFFETTO.search(frase)
                if a and b:
                    errori.append(f"ERRORE {nome} {i}: la frase collega «{a.group(0)}» a «{b.group(0)}»")
                    break
            chiave_testo = re.sub(r"\W+", " ", t.lower()).strip()
            if chiave_testo in visti and visti[chiave_testo] != i:
                errori.append(f"ERRORE {nome} {i}: identico a {visti[chiave_testo]}")
            visti.setdefault(chiave_testo, i)
    return errori


def errori_varieta(pazienti: list[str], congelati: set[str]) -> list[str]:
    """Formule ripetute per lo stesso livello di uno stato, in persone diverse: una coppia di parole piene che compare
    in più del 20% delle giornate di un livello (gruppi di almeno 15) e almeno nel doppio della sua quota su tutte le
    giornate. Si segnalano solo le giornate dei `pazienti` non ancora date all'estrattore."""
    giornate, livelli = {}, {}
    for pid in sorted(f.stem for f in PERCORSI.SCHEDE.glob("P*.md")):
        tt = testi([pid])
        for gg in info_scheda(pid).values():
            for g in gg:
                if g["id"] in tt:
                    giornate[g["id"]], livelli[g["id"]] = (pid, tt[g["id"]]), g["stati"]
    if not giornate:
        return []
    coppie = {i: {" ".join(p) for p in zip(_parole_piene(t), _parole_piene(t)[1:])} for i, (_, t) in giornate.items()}
    quota_tutti: dict[str, float] = {}
    for c in coppie.values():
        for x in c:
            quota_tutti[x] = quota_tutti.get(x, 0) + 1 / len(giornate)
    errori = []
    for s in "UETC":
        for k in range(1, 6):
            ids = [i for i in giornate if livelli[i].get(s) == k]
            if len(ids) < MIN_VARIETA:
                continue
            conta: dict[str, list[str]] = {}
            for i in ids:
                for x in coppie[i]:
                    conta.setdefault(x, []).append(i)
            massimo = int(SOGLIA_VARIETA * len(ids))
            for x, dove in sorted(conta.items(), key=lambda z: -len(z[1])):
                if len(dove) <= massimo:
                    break
                if len(dove) / len(ids) < 2 * quota_tutti[x] or len({giornate[i][0] for i in dove}) < 2:
                    continue
                da_rifare = sorted(i for i in dove if giornate[i][0] in pazienti and i not in congelati)
                if da_rifare:
                    errori.append(f"ERRORE varietà: «{x}» torna in {len(dove)} giornate su {len(ids)} con lo stesso "
                                  f"livello di uno stato (massimo {massimo}): {', '.join(da_rifare[:8])}")
    return errori


def errori_lotto(k: str) -> list[str]:
    """Formato delle letture di un lotto, fatti ammessi, una frase citata per ogni fatto, copiata dalla giornata."""
    giornate = leggi_lotto((PERCORSI.LETTURA / f"lotto_{k}.txt").read_text(encoding="utf-8"))
    f = PERCORSI.LETTURA / f"letture_{k}.txt"
    nome = f"lettura/{f.name}"
    if not f.exists():
        return [f"ERRORE {nome}: il file non esiste"]
    lett, scarti = leggi_letture(f.read_text(encoding="utf-8"))
    errori = [f"ERRORE {nome}: riga non valida: «{r[:70]}»" for r in scarti]
    mancano = [g for g in giornate if g not in lett]
    estranei = [g for g in lett if g not in giornate]
    if mancano:
        errori.append(f"ERRORE {nome}: mancano {', '.join(mancano)}")
    if estranei:
        errori.append(f"ERRORE {nome}: codici che non sono di questo lotto: {', '.join(estranei)}")
    for g, v in lett.items():
        if g not in giornate:
            continue
        r = v[0]
        if len(v) > 1:
            errori.append(f"ERRORE {nome} {g}: scritto due volte")
        if r["ignote"]:
            errori.append(f"ERRORE {nome} {g}: parole che non sono fatti: {' '.join(r['ignote'])}")
        if "cambiabile" in r["fatti"] and "brutto" not in r["fatti"]:
            errori.append(f"ERRORE {nome} {g}: «cambiabile» va solo insieme a «brutto»")
        if len(r["ordine"]) != len(r["fatti"]):
            errori.append(f"ERRORE {nome} {g}: un fatto è scritto due volte")
        if len(r["citazioni"]) != len(r["ordine"]):
            errori.append(f"ERRORE {nome} {g}: {len(r['ordine'])} fatti ma {len(r['citazioni'])} frasi tra « »")
            continue
        testo = _norm(" ".join(giornate[g]))
        for fatto, c in zip(r["ordine"], r["citazioni"]):
            if not _norm(c):
                errori.append(f"ERRORE {nome} {g}: la frase per «{fatto}» è vuota")
            elif _norm(c) not in testo:
                errori.append(f"ERRORE {nome} {g}: la frase per «{fatto}» non è nella giornata («{c[:60]}»)")
            elif len(c.split()) > 25:
                errori.append(f"ERRORE {nome} {g}: la frase per «{fatto}» è troppo lunga")
    return errori


def controlla() -> bool:
    """Tutti i controlli automatici, su tutti i testi e su tutte le letture."""
    terne_definizioni = _terne(F_DEFINIZIONI.read_text(encoding="utf-8"))
    pazienti = sorted(f.stem for f in PERCORSI.SCHEDE.glob("P*.md"))
    errori = [f"ERRORE testi/{f.name}: nome inatteso" for f in PERCORSI.TESTI.glob("*")
              if not RE_FILE_TESTO.match(f.name)]
    for p in pazienti:
        errori += _controlla_paziente(p, terne_definizioni) + errori_pienezza(p) + errori_realismo(p)
    congelati = set()
    if F_MAPPA.exists():
        ver = verita()
        congelati = {ver["giornate"][chiave(*v)]["id"] for v in json.loads(F_MAPPA.read_text(encoding="utf-8")).values()}
    errori += errori_varieta(pazienti, congelati)
    lotti = sorted(f.stem.split("_")[1] for f in PERCORSI.LETTURA.glob("lotto_*.txt"))
    for k in lotti:
        errori += errori_lotto(k)
    print(f"{len(pazienti)} pazienti, {len(lotti)} lotti di estrazione: "
          + ("nessun errore" if not errori else f"{len(errori)} errori"))
    for e in errori[:40]:
        print(e)
    return not errori


# ---------------------------------------------------------------- valutazione dell'estrazione
def letture() -> dict[str, dict]:
    """Chiave della giornata (paziente|settimana|giorno) → ciò che ha estratto l'estrattore."""
    mappa = json.loads(F_MAPPA.read_text(encoding="utf-8"))
    out = {}
    for f in sorted(PERCORSI.LETTURA.glob("letture_*.txt")):
        lett, _ = leggi_letture(f.read_text(encoding="utf-8"))
        out.update({chiave(*mappa[g]): v[0] for g, v in lett.items() if g in mappa})
    return out


def fatti_della_giornata(g: dict) -> set[str]:
    """Eventi veri di una giornata della verità, nel vocabolario dell'estrattore."""
    f = g["fatti"]
    return {x for x in ("brutto", "cambiabile", "bello", "ritirata") if f[x]} | set(f["esercizi"])


def letti_per_intero(ver: dict, lett: dict) -> list[str]:
    """Pazienti con tutte le giornate annotate estratte."""
    scritte: dict[str, list[str]] = {}
    for k, g in ver["giornate"].items():
        if g["scritto"]:
            scritte.setdefault(g["paz"], []).append(k)
    return sorted(p for p, kk in scritte.items() if all(k in lett for k in kk))


def quote_letti_male(ver: dict, lett: dict) -> dict[str, float]:
    """Per ogni paziente, la quota di valori estratti male su tutti i suoi giorni, stati ed eventi insieme. Un giorno
    non annotato non dà niente: i suoi quattro stati e i suoi eventi veri contano come errori; uno stato non trovato
    conta come errore."""
    out = {}
    for pid in letti_per_intero(ver, lett):
        sbagliati = totali = 0
        for k, g in ver["giornate"].items():
            if g["paz"] != pid:
                continue
            veri, r = fatti_della_giornata(g), lett.get(k)
            totali += 4 + len(FATTI)
            if r is None:
                sbagliati += 4 + len(veri)
                continue
            sbagliati += sum(r[s] != g["livelli"][s] for s in "UETC")
            sbagliati += len(veri ^ set(r["fatti"]))
        out[pid] = sbagliati / totali
    return out


def quartile_meno_leggibile(quote: dict[str, float]) -> list[str]:
    ordine = sorted(quote, key=lambda p: (-quote[p], p))
    return ordine[:max(1, round(len(ordine) / 4))]


def _kappa(coppie: list[tuple[int, int]], K: int, pesi: str) -> float:
    """Kappa di Cohen (pesi "nessuno" o "quadratici")."""
    if not coppie:
        return float("nan")
    O = [[0] * K for _ in range(K)]
    for x, y in coppie:
        O[x][y] += 1
    n = len(coppie)
    r = [sum(O[i]) for i in range(K)]
    c = [sum(O[i][j] for i in range(K)) for j in range(K)]

    def w(i, j):
        if pesi == "nessuno":
            return float(i != j)
        d = abs(i - j) / (K - 1)
        return d * d if pesi == "quadratici" else d
    oss = sum(w(i, j) * O[i][j] for i in range(K) for j in range(K)) / n
    att = sum(w(i, j) * r[i] * c[j] for i in range(K) for j in range(K)) / (n * n)
    return 1 - oss / att if att > 0 else float("nan")


def _misure(chiavi: list[str], ver: dict, lett: dict) -> dict:
    """Copertura (stato trovato), accuratezza se trovato (esatto, entro un livello, kappa) ed eventi."""
    out = {"giornate": len(chiavi), "stati": {}, "fatti": {}}
    for s in "UETC":
        coppie = [(ver["giornate"][k]["livelli"][s] - 1, lett[k][s] - 1) for k in chiavi if lett[k][s] is not None]
        conf = [[0] * 6 for _ in range(5)]                               # ultima colonna: non trovato
        for k in chiavi:
            x, y = ver["giornate"][k]["livelli"][s] - 1, lett[k][s]
            conf[x][5 if y is None else y - 1] += 1
        out["stati"][s] = {"trovato": len(coppie) / max(1, len(chiavi)),
                           "kappa_quadratico": _kappa(coppie, 5, "quadratici"),
                           "esatto": sum(x == y for x, y in coppie) / max(1, len(coppie)),
                           "entro_1": sum(abs(x - y) <= 1 for x, y in coppie) / max(1, len(coppie)),
                           "scarto_medio": sum(y - x for x, y in coppie) / max(1, len(coppie)), "confusione": conf}
    for f in FATTI:
        coppie = [(int(f in fatti_della_giornata(ver["giornate"][k])), int(f in lett[k]["fatti"])) for k in chiavi]
        out["fatti"][f] = {"veri": sum(x for x, _ in coppie), "letti": sum(y for _, y in coppie),
                           "presi": sum(x and y for x, y in coppie), "kappa": _kappa(coppie, 2, "nessuno")}
    return out


def valuta() -> dict:
    """Qualità dell'estrazione: in tutto, per stile, per tecnica della settimana (l'errore non deve dipendere dalla
    tecnica), per paziente; realismo dei testi; parole delle istruzioni finite nei testi."""
    ver, lett, tt = verita(), letture(), testi()
    chiavi = sorted(lett)
    paz = {p["id"]: p for p in ver["pazienti"]}
    ris = {"giornate_lette": len(chiavi), "tutte": _misure(chiavi, ver, lett), "per_stile": {}, "per_tecnica": {},
           "per_persona": {}, "realismo": {}}
    for t in STILI:
        ch = [k for k in chiavi if paz[ver["giornate"][k]["paz"]]["stile"] == t]
        if ch:
            ris["per_stile"][NOMI_STILI[t]] = _misure(ch, ver, lett)
    for tec in ("T0", "T1", "T2", "T3"):
        ch = [k for k in chiavi if paz[ver["giornate"][k]["paz"]]["sedute"][ver["giornate"][k]["sett"]] == tec]
        if ch:
            m = _misure(ch, ver, lett)
            ris["per_tecnica"][tec] = {s: {"trovato": v["trovato"], "scarto_medio": v["scarto_medio"]}
                                       for s, v in m["stati"].items()} | {"giornate": len(ch)}
    quote = quote_letti_male(ver, lett)
    ris["per_persona"] = {pid: {"stile": NOMI_STILI[paz[pid]["stile"]], "quota_letti_male": q}
                          for pid, q in quote.items()}
    ris["quartile_meno_leggibile"] = quartile_meno_leggibile(quote)
    for t in STILI:
        tx = [tt[ver["giornate"][k]["id"]] for k in chiavi if paz[ver["giornate"][k]["paz"]]["stile"] == t]
        if tx:
            parole = [len(x.split()) for x in tx]
            ris["realismo"][NOMI_STILI[t]] = {"giornate": len(tx), "parole_mediana": statistics.median(parole),
                                              **{k: sum(bool(re.search(rx, x, re.I)) for x in tx) / len(tx)
                                                 for k, rx in REALISMO.items()}}
    tutti = list(tt.values())

    def quota(rx):
        return sum(bool(rx.search(x)) for x in tutti) / max(1, len(tutti))
    ris["fughe"] = {"etichette": quota(ETICHETTE), "numeri_e_nomi_tecnici": quota(NUMERI_E_NOMI_TECNICI),
                    "sigle": quota(SIGLE)}
    ris["costo"] = {"giornate_scritte": len(tutti),
                    "parole_per_giornata": sum(len(x.split()) for x in tutti) / max(1, len(tutti)),
                    "token_totali_circa": sum(len(x) for x in tutti) / 4}
    PERCORSI.RISULTATI.mkdir(parents=True, exist_ok=True)
    (PERCORSI.RISULTATI / "qualita_estrazione.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1),
                                                                encoding="utf-8")
    _stampa(ris)
    return ris


def _stampa(r: dict) -> None:
    def righe(m: dict, rientro: str = "  ") -> None:
        for s, v in m["stati"].items():
            print(f"{rientro}{s}: trovato {v['trovato']:.0%} · se trovato: kappa {v['kappa_quadratico']:.2f}, esatto "
                  f"{v['esatto']:.0%}, entro 1 {v['entro_1']:.0%}, scarto medio {v['scarto_medio']:+.2f}")
        print(rientro + "eventi: " + " · ".join(f"{f} {v['presi']}/{v['veri']} (estratti {v['letti']}, kappa "
                                               f"{v['kappa']:.2f})" for f, v in m["fatti"].items()))
    print(f"giornate estratte {r['giornate_lette']}")
    righe(r["tutte"])
    for t, m in r["per_stile"].items():
        print(f"\n-- stile {t} ({m['giornate']} giornate)")
        righe(m)
    print("\nper tecnica della settimana (scarto medio se trovato; trovato):")
    for tec, m in r["per_tecnica"].items():
        print(f"  {tec} ({m['giornate']} giornate): " + " · ".join(
            f"{s} {m[s]['scarto_medio']:+.2f} ({m[s]['trovato']:.0%})" for s in "UETC"))
    print("\nper paziente, quota di valori estratti male (giorni non annotati compresi):")
    for pid, v in sorted(r["per_persona"].items(), key=lambda x: -x[1]["quota_letti_male"]):
        print(f"  {pid} {v['stile']:11s} {v['quota_letti_male']:.0%}")
    print(f"quartile meno leggibile: {', '.join(r['quartile_meno_leggibile'])}")


def main() -> None:
    comandi = {"prepara": prepara, "controlla": controlla, "valuta": valuta}
    if len(sys.argv) < 2 or sys.argv[1] not in comandi:
        sys.exit(__doc__)
    comandi[sys.argv[1]]()


if __name__ == "__main__":
    main()
