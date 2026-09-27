"""Text normalization for names and addresses (v0 baseline; owner: Shankhadeep).

Contract: normalize_records(records) returns records plus these string columns:
    name_norm     cleaned name, legal words mapped to one canonical form, word order kept
    name_core     name_norm minus legal forms and stop words (the distinctive part)
    legal_form    sorted canonical legal tokens, e.g. "ltd pvt"
    addr_norm     cleaned address, null placeholders removed, street words abbreviated
    postcode      postal code if found, else ""
    addr_numbers  sorted unique numbers in the address (leading zeros stripped), space-joined
    city, state   "" until parsing is implemented
    script        "LATIN" or the first non-Latin script seen in the name (e.g. "DEVANAGARI")
    name_phon     script-independent phonetic key of the name (ber.translit.phonetic), so that
                  "Best Infotech Ltd" and "बेस्ट इंफोटेक लिमिटेड" both give "bst anftk"

CLI: python -m ber.normalize --split dev     # reads {split}_records, writes {split}_norm
"""
import argparse
import os
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from . import config
from .io_utils import load
from .translit import phonetic

_LATIN_MARKS = re.compile("[\u0300-\u036f]")      # accents on Latin letters only; Indic vowel signs are safe
# ASCII punctuation, general punctuation block, Latin-1 symbols, Devanagari danda. NOT \W: it would
# delete Indic vowel signs, which Python does not count as word characters.
_PUNCT = re.compile("[!-/:-@\\[-`{-~\u2010-\u2027\u00a0-\u00bf\u0964\u0965]")
_SPACES = re.compile(r"\s+")
_NULLS = {"null", "none", "nan", "na", "n/a"}

LEGAL = {
    "private": "pvt", "pvt": "pvt", "limited": "ltd", "ltd": "ltd", "incorporated": "inc", "inc": "inc",
    "corporation": "corp", "corp": "corp", "company": "co", "co": "co", "llc": "llc", "llp": "llp",
    "plc": "plc", "pc": "pc", "lp": "lp", "public": "public",
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "eurl": "eurl", "sa": "sa", "snc": "snc", "sci": "sci",
    "cie": "cie",
    "ets": "ets",
    "etablissements": "ets",
    "compagnie": "cie",
    "societe": "ste",
    "ste": "ste",
    "groupe": "grp",
    "grp": "grp",
}
STOP = {"and", "the", "of", "et"}
ADDR_ABBR = {
    "street": "st", "road": "rd", "avenue": "ave", "av": "ave", "boulevard": "blvd", "bd": "blvd",
    "drive": "dr", "lane": "ln", "court": "ct", "place": "pl", "highway": "hwy", "parkway": "pkwy",
    "apartment": "apt", "suite": "ste", "number": "no", "north": "n", "south": "s", "east": "e", "west": "w",
    # "ST" is also wrongly expanded to "SAINT" in the data (and French "Saint-Nazaire" / "St-Nazaire")
    "saint": "st", "sainte": "ste",
    # French street types (France is only in test): full word and common abbreviation -> one token
    "rue": "r", "impasse": "imp", "chemin": "ch", "che": "ch", "route": "rte", "allee": "all",
    "quai": "qu", "cours": "crs", "faubourg": "fg", "square": "sq", "residence": "res", "batiment": "bat",
    "bis": "",
    "ter": "",
}


def clean(text: str) -> str:
    """Lowercase, strip Latin accents, '&' -> 'and', punctuation -> space, collapse spaces."""
    t = unicodedata.normalize("NFKD", text)
    t = unicodedata.normalize("NFC", _LATIN_MARKS.sub("", t)).lower().replace("&", " and ")
    return _SPACES.sub(" ", _PUNCT.sub(" ", t)).strip()


def script_of(text: str) -> str:
    """'LATIN' unless the text contains letters from another script; then that script's name."""
    for ch in text:
        if ch.isalpha() and ord(ch) > 0x24F:
            return unicodedata.name(ch, "OTHER").split()[0]
    return "LATIN"


def norm_name(raw: str) -> tuple:
    """-> (name_norm, name_core, legal_form)."""
    toks = [LEGAL.get(t, t) for t in clean(raw).split()]
    legal = sorted({t for t in toks if t in LEGAL.values()})
    core = [t for t in toks if t not in LEGAL.values() and t not in STOP]
    return " ".join(toks), " ".join(core), " ".join(legal)


def norm_addr(raw: str) -> tuple:
    """-> (addr_norm, postcode, addr_numbers)."""
    toks = [t for t in clean(raw.replace("<NULL>", " ")).split() if t not in _NULLS]
    # isdecimal (not isdigit): int() accepts any decimal digit, including Devanagari, but not "²"
    toks = [str(int(t)) if t.isdecimal() else ADDR_ABBR.get(t, t) for t in toks]
    toks = [t for t in toks if t]                       # words mapped to "" (e.g. "bis") are dropped
    nums = sorted({t for t in toks if t.isdecimal()}, key=lambda x: (len(x), x))
    post = next((t for t in toks if t.isdecimal() and len(t) == 6), "")
    return " ".join(toks), post, " ".join(nums)


COLS = ["name_norm", "name_core", "legal_form", "addr_norm", "postcode", "addr_numbers", "script", "name_phon"]
_FORMERLY = re.compile(r"\b(?:formerly(?:\s+known\s+as)?|f/k/a|fka)\b\s*:?\s*", re.IGNORECASE)


def _former_name(raw: str) -> str:
    """For rename notes ("Wexjax formerly Horizon Mountain Securities LP") return the former name, which is
    what the clean S1 list holds; otherwise the name unchanged. Used for the phonetic key only."""
    parts = _FORMERLY.split(raw, maxsplit=1)
    return parts[1] if len(parts) == 2 and parts[0].strip() and parts[1].strip() else raw



def _chunk_frame(args) -> pd.DataFrame:
    """Normalize one chunk in a worker and return it as a compact DataFrame (not Python tuples)."""
    names, addrs = args
    rows = [(*norm_name(n), *norm_addr(a), script_of(n), phonetic(_former_name(n))) for n, a in zip(names, addrs)]
    return pd.DataFrame(rows, columns=COLS)


def normalize_records(rec: pd.DataFrame, workers: int = max(1, (os.cpu_count() or 2) // 2),
                      step: int = 200_000) -> pd.DataFrame:
    """Add the contract columns to a records table (see module docstring).

    Memory: only about 2 x workers chunks are in flight at once, and each finished chunk is a
    DataFrame with Arrow-backed strings, so 12M records fit comfortably in 24 GB.
    """
    def chunks():
        for i in range(0, len(rec), step):
            yield rec["name_raw"].iloc[i:i + step].tolist(), rec["addr_raw"].iloc[i:i + step].tolist()

    parts = []
    if workers > 1 and len(rec) > step:
        with ProcessPoolExecutor(workers) as ex:
            pending = []
            for c in chunks():
                pending.append(ex.submit(_chunk_frame, c))
                if len(pending) >= 2 * workers:
                    parts.append(pending.pop(0).result())     # FIFO keeps row order
            parts += [f.result() for f in pending]
    else:
        parts = [_chunk_frame(c) for c in chunks()]
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    out.index = rec.index
    out["city"], out["state"] = "", ""
    return pd.concat([rec, out], axis=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    df = normalize_records(load(a.split, "records"))
    df.to_parquet(config.interim(a.split, "norm"), index=False)
    print(f"{a.split}_norm: {len(df):,} rows")
