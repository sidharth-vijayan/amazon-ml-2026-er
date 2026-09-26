"""
Self-contained normalization for Business Entity Resolution.

Design goals
------------
- No external data, APIs, registries, gazetteers, or lookups.
- Hand-written transliteration and vocabulary maps only.
- Deterministic normalization.
- Preserve the required contract columns.
- Suitable for large parquet datasets.

Required output columns
-----------------------
name_norm
name_core
legal_form
addr_norm
postcode
addr_numbers
city
state
script
"""

from __future__ import annotations

import argparse
import os
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable

import pandas as pd


# ============================================================
# BASIC REGEX
# ============================================================

NULLS = {
    "",
    "nan",
    "none",
    "null",
    "n/a",
    "na",
    "not available",
    "unknown",
}

# Punctuation only. Do NOT remove Indic combining marks.
PUNCT_RE = re.compile(
    r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~"""
    r"""\u2010-\u2027\u00a0-\u00bf\u0964\u0965]"""
)

SPACE_RE = re.compile(r"\s+")

MULTISPACE_RE = re.compile(r"\s+")

WEB_DOMAIN_RE = re.compile(
    r"\b(?:https?://)?(?:www\.)?"
    r"(?:[a-z0-9-]+\.)+"
    r"(?:com|org|net|co|in|io|ai|biz|info|fr|de|uk|us|ca|au)"
    r"(?:\.[a-z]{2})?\b",
    re.I,
)

HANDLE_RE = re.compile(r"(?<!\w)[@#][\w.-]+", re.UNICODE)

MIXED_NUMBER_RE = re.compile(r"^\d+[A-Za-z]$", re.I)

NUMBER_RE = re.compile(r"\d+")


# ============================================================
# LEGAL FORMS
# ============================================================

LEGAL = {
    # Generic
    "limited": "ltd",
    "ltd": "ltd",
    "ltd.": "ltd",
    "corporation": "corp",
    "corp": "corp",
    "corp.": "corp",
    "incorporated": "inc",
    "inc": "inc",
    "inc.": "inc",
    "company": "co",
    "co": "co",
    "co.": "co",
    "llc": "llc",
    "llp": "llp",
    "plc": "plc",
    "gmbh": "gmbh",
    "s.a.": "sa",
    "sa": "sa",
    "ag": "ag",

    # India
    "private": "pvt",
    "pvt": "pvt",
    "pvt.": "pvt",
    "proprietary": "proprietary",

    # France / French
    "sarl": "sarl",
    "s.a.r.l": "sarl",
    "sas": "sas",
    "sasu": "sasu",
    "eurl": "eurl",
    "sci": "sci",
    "s.n.c": "snc",
    "snc": "snc",
    "societe": "societe",

    # Challenge-specific generic variants
    "india": "india",
}

LEGAL_PHRASES = {
    "private limited": "pvt ltd",
    "private ltd": "pvt ltd",
    "pvt limited": "pvt ltd",
    "pvt ltd": "pvt ltd",

    "private company": "pvt co",
    "public limited": "public ltd",

    "s a r l": "sarl",
    "s a s": "sas",
    "s a": "sa",

    "and cie": "cie",
    "et cie": "cie",
}

# Words which may be removed from name_core.
PROFESSIONAL_SUFFIXES = {
    "architect",
    "architects",
    "engineering",
    "engineers",
    "consulting",
    "consultants",
    "technologies",
    "technology",
    "solutions",
    "services",
    "systems",
    "international",
    "group",
    "holdings",
}

STOP_WORDS = {
    "the",
    "and",
    "&",
    "of",
    "for",
}


# ============================================================
# ADDRESS ABBREVIATIONS
# ============================================================

ADDR_ABBR = {
    # Generic / US-style
    "street": "st",
    "st": "st",
    "st.": "st",
    "saint": "st",

    "road": "rd",
    "rd": "rd",
    "rd.": "rd",

    "avenue": "ave",
    "ave": "ave",
    "ave.": "ave",

    "boulevard": "blvd",
    "blvd": "blvd",
    "blvd.": "blvd",

    "drive": "dr",
    "dr": "dr",
    "dr.": "dr",

    "lane": "ln",
    "ln": "ln",

    "court": "ct",
    "ct": "ct",

    "place": "pl",
    "pl": "pl",

    "parkway": "pkwy",
    "pkwy": "pkwy",

    "highway": "hwy",
    "hwy": "hwy",

    "terrace": "ter",
    "ter": "ter",

    "circle": "cir",
    "cir": "cir",

    "square": "sq",
    "sq": "sq",

    "apartment": "apt",
    "apt": "apt",

    "suite": "ste",
    "ste": "ste",

    "floor": "fl",
    "fl": "fl",

    "building": "bldg",
    "bldg": "bldg",

    "unit": "unit",

    "number": "no",
    "no": "no",

    # India
    "flat": "flat",
    "plot": "plot",
    "phase": "phase",
    "sector": "sector",

    # France
    "rue": "rue",
    "avenue": "ave",
    "boulevard": "bd",
    "chemin": "chemin",
    "route": "rte",
    "place": "pl",
}


# ============================================================
# STATE ALIASES
# ============================================================

STATE_ALIASES = {
    # -------------------------
    # US
    # -------------------------
    "alabama": "al",
    "al": "al",

    "alaska": "ak",
    "ak": "ak",

    "arizona": "az",
    "az": "az",

    "arkansas": "ar",
    "ar": "ar",

    "california": "ca",
    "ca": "ca",

    "colorado": "co",
    "co": "co",

    "connecticut": "ct",
    "ct": "ct",

    "delaware": "de",
    "de": "de",

    "florida": "fl",
    "fl": "fl",

    "georgia": "ga",
    "ga": "ga",

    "hawaii": "hi",
    "hi": "hi",

    "idaho": "id",
    "id": "id",

    "illinois": "il",
    "il": "il",

    "indiana": "in",
    "in": "in",

    "iowa": "ia",
    "ia": "ia",

    "kansas": "ks",
    "ks": "ks",

    "kentucky": "ky",
    "ky": "ky",

    "louisiana": "la",
    "la": "la",

    "maine": "me",
    "me": "me",

    "maryland": "md",
    "md": "md",

    "massachusetts": "ma",
    "ma": "ma",

    "michigan": "mi",
    "mi": "mi",

    "minnesota": "mn",
    "mn": "mn",

    "mississippi": "ms",
    "ms": "ms",

    "missouri": "mo",
    "mo": "mo",

    "montana": "mt",
    "mt": "mt",

    "nebraska": "ne",
    "ne": "ne",

    "nevada": "nv",
    "nv": "nv",

    "new hampshire": "nh",
    "nh": "nh",

    "new jersey": "nj",
    "nj": "nj",

    "new mexico": "nm",
    "nm": "nm",

    "new york": "ny",
    "ny": "ny",

    "north carolina": "nc",
    "nc": "nc",

    "north dakota": "nd",
    "nd": "nd",

    "ohio": "oh",
    "oh": "oh",

    "oklahoma": "ok",
    "ok": "ok",

    "oregon": "or",
    "or": "or",

    "pennsylvania": "pa",
    "pa": "pa",

    "rhode island": "ri",
    "ri": "ri",

    "south carolina": "sc",
    "sc": "sc",

    "south dakota": "sd",
    "sd": "sd",

    "tennessee": "tn",
    "tn": "tn",

    "texas": "tx",
    "tx": "tx",

    "utah": "ut",
    "ut": "ut",

    "vermont": "vt",
    "vt": "vt",

    "virginia": "va",
    "va": "va",

    "washington": "wa",
    "wa": "wa",

    "west virginia": "wv",
    "wv": "wv",

    "wisconsin": "wi",
    "wi": "wi",

    "wyoming": "wy",
    "wy": "wy",

    # -------------------------
    # India
    # -------------------------
    "andhra pradesh": "ap",
    "ap": "ap",

    "arunachal pradesh": "ar",
    "ar": "ar",

    "assam": "as",
    "as": "as",

    "bihar": "br",
    "br": "br",

    "chhattisgarh": "cg",
    "cg": "cg",

    "goa": "ga",
    "ga": "ga",

    "gujarat": "gj",
    "gj": "gj",

    "haryana": "hr",
    "hr": "hr",

    "himachal pradesh": "hp",
    "hp": "hp",

    "jharkhand": "jh",
    "jh": "jh",

    "karnataka": "ka",
    "ka": "ka",

    "kerala": "kl",
    "kl": "kl",

    "madhya pradesh": "mp",
    "mp": "mp",

    "maharashtra": "mh",
    "mh": "mh",

    "manipur": "mn",
    "mn": "mn",

    "meghalaya": "ml",
    "ml": "ml",

    "mizoram": "mz",
    "mz": "mz",

    "nagaland": "nl",
    "nl": "nl",

    "odisha": "od",
    "orissa": "od",
    "od": "od",

    "punjab": "pb",
    "pb": "pb",

    "rajasthan": "rj",
    "rj": "rj",

    "sikkim": "sk",
    "sk": "sk",

    "tamil nadu": "tn",
    "tn": "tn",

    "telangana": "ts",
    "tg": "ts",
    "ts": "ts",

    "tripura": "tr",
    "tr": "tr",

    "uttar pradesh": "up",
    "up": "up",

    "uttarakhand": "uk",
    "uk": "uk",

    "west bengal": "wb",
    "wb": "wb",

    # -------------------------
    # France
    # -------------------------
    "alsace": "alsace",
    "aquitaine": "aquitaine",
    "auvergne": "auvergne",
    "brittany": "brittany",
    "bretagne": "bretagne",
    "burgundy": "burgundy",
    "bourgogne": "bourgogne",
    "normandy": "normandy",
    "normandie": "normandie",
    "occitanie": "occitanie",
    "ile de france": "ile de france",
}


# ============================================================
# CITY ALIASES
# ============================================================

CITY_ALIASES = {
    "new york city": "new york",
    "nyc": "new york",

    "san francisco": "san francisco",
    "sf": "san francisco",

    "los angeles": "los angeles",
    "la": "los angeles",

    "washington dc": "washington",
    "washington d c": "washington",

    "paris": "paris",
    "lyon": "lyon",
    "marseille": "marseille",

    "mumbai": "mumbai",
    "bombay": "mumbai",

    "bengaluru": "bengaluru",
    "bangalore": "bengaluru",

    "chennai": "chennai",
    "madras": "chennai",

    "kolkata": "kolkata",
    "calcutta": "kolkata",

    "pune": "pune",
    "nagpur": "nagpur",
    "hyderabad": "hyderabad",
    "delhi": "delhi",
    "new delhi": "delhi",

    # Example from the challenge/dev data
    "soln": "solon",
    "solon": "solon",
}


# ============================================================
# HAND-WRITTEN INDIAN SCRIPT TRANSLITERATION
# ============================================================

DEVANAGARI = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee",
    "उ": "u", "ऊ": "oo", "ए": "e", "ऐ": "ai",
    "ओ": "o", "औ": "au",

    "क": "k", "ख": "kh", "ग": "g", "घ": "gh",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh",
    "त": "t", "थ": "th", "द": "d", "ध": "dh",
    "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh",
    "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",

    "क्ष": "ksh",
    "त्र": "tr",
    "ज्ञ": "gy",

    "ा": "a", "ि": "i", "ी": "i",
    "ु": "u", "ू": "u",
    "े": "e", "ै": "ai",
    "ो": "o", "ौ": "au",

    "ं": "n", "ः": "h", "ँ": "n",
    "्": "",
}

TELUGU = {
    "అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "ee",
    "ఉ": "u", "ఊ": "oo", "ఎ": "e", "ఏ": "e",
    "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au",

    "క": "k", "ఖ": "kh", "గ": "g", "ఘ": "gh",
    "చ": "ch", "ఛ": "chh", "జ": "j", "ఝ": "jh",
    "ట": "t", "ఠ": "th", "డ": "d", "ఢ": "dh",
    "త": "t", "థ": "th", "ద": "d", "ధ": "dh",
    "న": "n",
    "ప": "p", "ఫ": "ph", "బ": "b", "భ": "bh",
    "మ": "m",
    "య": "y", "ర": "r", "ల": "l", "వ": "v",
    "శ": "sh", "ష": "sh", "స": "s", "హ": "h",

    "ా": "a", "ి": "i", "ీ": "i",
    "ు": "u", "ూ": "u",
    "ె": "e", "ే": "e",
    "ై": "ai", "ొ": "o", "ో": "o", "ౌ": "au",
    "్": "",
    "ం": "m", "ః": "h",
}

KANNADA = {
    "ಅ": "a", "ಆ": "aa", "ಇ": "i", "ಈ": "ee",
    "ಉ": "u", "ಊ": "oo", "ಎ": "e", "ಏ": "e",
    "ಐ": "ai", "ಒ": "o", "ಓ": "o", "ಔ": "au",

    "ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh",
    "ಚ": "ch", "ಛ": "chh", "ಜ": "j", "ಝ": "jh",
    "ಟ": "t", "ಠ": "th", "ಡ": "d", "ಢ": "dh",
    "ತ": "t", "ಥ": "th", "ದ": "d", "ಧ": "dh",
    "ನ": "n",
    "ಪ": "p", "ಫ": "ph", "ಬ": "b", "ಭ": "bh",
    "ಮ": "m",
    "ಯ": "y", "ರ": "r", "ಲ": "l", "ವ": "v",
    "ಶ": "sh", "ಷ": "sh", "ಸ": "s", "ಹ": "h",

    "ಾ": "a", "ಿ": "i", "ೀ": "i",
    "ು": "u", "ೂ": "u",
    "ೆ": "e", "ೇ": "e",
    "ೈ": "ai", "ೊ": "o", "ೋ": "o", "ೌ": "au",
    "್": "",
    "ಂ": "m", "ಃ": "h",
}

TAMIL = {
    "அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ee",
    "உ": "u", "ஊ": "oo", "எ": "e", "ஏ": "e",
    "ஐ": "ai", "ஒ": "o", "ஓ": "o", "ஔ": "au",

    "க": "k",
    "ங": "ng",
    "ச": "s",
    "ஞ": "ny",
    "ட": "t",
    "ண": "n",
    "த": "t",
    "ந": "n",
    "ப": "p",
    "ம": "m",
    "ய": "y",
    "ர": "r",
    "ல": "l",
    "வ": "v",
    "ழ": "zh",
    "ள": "l",
    "ற": "r",
    "ன": "n",

    "ா": "a", "ி": "i", "ீ": "i",
    "ு": "u", "ூ": "u",
    "ெ": "e", "ே": "e",
    "ை": "ai", "ொ": "o", "ோ": "o", "ௌ": "au",
    "்": "",
    "ஂ": "m",
}

GUJARATI = {
    "અ": "a", "આ": "aa", "ઇ": "i", "ઈ": "ee",
    "ઉ": "u", "ઊ": "oo", "એ": "e", "ઐ": "ai",
    "ઓ": "o", "ઔ": "au",

    "ક": "k", "ખ": "kh", "ગ": "g", "ઘ": "gh",
    "ચ": "ch", "છ": "chh", "જ": "j", "ઝ": "jh",
    "ટ": "t", "ઠ": "th", "ડ": "d", "ઢ": "dh",
    "ત": "t", "થ": "th", "દ": "d", "ધ": "dh",
    "ન": "n",
    "પ": "p", "ફ": "ph", "બ": "b", "ભ": "bh",
    "મ": "m",
    "ય": "y", "ર": "r", "લ": "l", "વ": "v",
    "શ": "sh", "ષ": "sh", "સ": "s", "હ": "h",

    "ા": "a", "િ": "i", "ી": "i",
    "ુ": "u", "ૂ": "u",
    "ે": "e", "ૈ": "ai",
    "ો": "o", "ૌ": "au",
    "્": "",
    "ં": "n",
}


SCRIPT_MAPS = {
    "DEVANAGARI": DEVANAGARI,
    "TELUGU": TELUGU,
    "KANNADA": KANNADA,
    "TAMIL": TAMIL,
    "GUJARATI": GUJARATI,
}


# Common business words are deliberately hand-written.
COMMON_NATIVE_WORDS = {
    # Devanagari
    "बेस्ट": "best",
    "इंफोटेक": "infotech",
    "लिमिटेड": "limited",
    "प्राइवेट": "private",
    "टेक्नोलॉजी": "technology",
    "टेक्नोलॉजीज": "technologies",
    "सॉल्यूशंस": "solutions",
    "सर्विसेज": "services",
    "इंजीनियरिंग": "engineering",

    # Telugu
    "లిమిటెడ్": "limited",
    "ప్రైవేట్": "private",
    "టెక్నాలజీ": "technology",

    # Kannada
    "ಲಿಮಿಟೆಡ್": "limited",
    "ಪ್ರೈವೇಟ್": "private",
    "ಟೆಕ್ನಾಲಜಿ": "technology",

    # Tamil
    "லிமிடெட்": "limited",
    "பிரைவேட்": "private",

    # Gujarati
    "લિમિટેડ": "limited",
    "પ્રાઇવેટ": "private",
}


# ============================================================
# SCRIPT DETECTION
# ============================================================

def script_of(text: str) -> str:
    """
    Return the first meaningful Unicode script encountered.
    """
    for ch in str(text):
        name = unicodedata.name(ch, "")

        if "DEVANAGARI" in name:
            return "DEVANAGARI"
        if "TELUGU" in name:
            return "TELUGU"
        if "KANNADA" in name:
            return "KANNADA"
        if "TAMIL" in name:
            return "TAMIL"
        if "GUJARATI" in name:
            return "GUJARATI"
        if "BENGALI" in name:
            return "BENGALI"
        if "GURMUKHI" in name:
            return "GURMUKHI"
        if "MALAYALAM" in name:
            return "MALAYALAM"
        if "LATIN" in name:
            return "LATIN"

    return "OTHER"


# ============================================================
# UNICODE NORMALIZATION
# ============================================================

def strip_latin_accents(text: str) -> str:
    """
    Remove diacritics from Latin letters while preserving
    non-Latin scripts.

    Example:
        Córporation -> Corporation
        Société -> Societe
    """
    out = []

    for ch in text:
        decomposed = unicodedata.normalize("NFD", ch)

        if not decomposed:
            continue

        base = decomposed[0]
        base_name = unicodedata.name(base, "")

        if "LATIN" in base_name:
            out.append(base)
        else:
            out.append(decomposed)

    return "".join(out)


# ============================================================
# TRANSLITERATION
# ============================================================

def transliterate_word(word: str, script: str) -> str:
    """
    Hand-written character transliteration.

    No external transliteration package or data source.
    """
    if not word:
        return word

    if word in COMMON_NATIVE_WORDS:
        return COMMON_NATIVE_WORDS[word]

    mapping = SCRIPT_MAPS.get(script)

    if not mapping:
        return word

    # Longest symbols first for combinations such as क्ष.
    result = word

    for native, latin in sorted(
        mapping.items(),
        key=lambda x: len(x[0]),
        reverse=True,
    ):
        result = result.replace(native, latin)

    return result


def transliterate_text(text: str) -> str:
    """
    Transliterate supported Indian scripts into Latin.

    Word-level common vocabulary is attempted first,
    followed by character-level transliteration.
    """
    script = script_of(text)

    if script == "LATIN":
        return text

    mapping = SCRIPT_MAPS.get(script)

    if mapping is None:
        return text

    words = text.split()

    out = []

    for word in words:
        # Preserve punctuation attached to words.
        leading = re.match(r"^\W*", word, re.UNICODE)
        trailing = re.search(r"\W*$", word, re.UNICODE)

        prefix = leading.group(0) if leading else ""
        suffix = trailing.group(0) if trailing else ""

        core_start = len(prefix)
        core_end = len(word) - len(suffix) if suffix else len(word)

        core = word[core_start:core_end]

        if core in COMMON_NATIVE_WORDS:
            converted = COMMON_NATIVE_WORDS[core]
        else:
            converted = transliterate_word(core, script)

        out.append(prefix + converted + suffix)

    return " ".join(out)


# ============================================================
# GENERAL CLEANING
# ============================================================

def clean(raw: object) -> str:
    """
    Basic deterministic string normalization.
    """
    if raw is None:
        return ""

    text = str(raw).strip()

    if not text:
        return ""

    # Detect null-like values.
    if text.casefold() in NULLS:
        return ""

    # Unicode normalization first.
    text = unicodedata.normalize("NFKC", text)

    # Transliterate supported Indian scripts before
    # Latin accent removal.
    text = transliterate_text(text)

    # Remove Latin accents.
    text = strip_latin_accents(text)

    # Lowercase.
    text = text.casefold()

    # Website / social handles.
    text = HANDLE_RE.sub(" ", text)
    text = WEB_DOMAIN_RE.sub(" ", text)

    # Punctuation -> spaces.
    text = PUNCT_RE.sub(" ", text)

    # Collapse whitespace.
    text = SPACE_RE.sub(" ", text).strip()

    return text


# ============================================================
# WEBSITE / HANDLE CLEANUP
# ============================================================

def website_cleanup(raw: object) -> tuple[str, int]:
    """
    Return cleaned website/handle text and whether the input
    looks like a web/handle identifier.
    """
    if raw is None:
        return "", 0

    text = str(raw).strip().casefold()

    if not text:
        return "", 0

    is_web = 0

    if (
        "http://" in text
        or "https://" in text
        or "www." in text
        or "@" in text
        or "#" in text
        or re.search(r"\.[a-z]{2,6}(?:\.[a-z]{2})?$", text)
    ):
        is_web = 1

    text = re.sub(r"^https?://", "", text)
    text = re.sub(r"^www\.", "", text)

    text = re.sub(
        r"\.(?:co\.in|com\.au|co\.uk|com|org|net|io|ai|biz|info|fr|de|in|us|ca|au)$",
        "",
        text,
        flags=re.I,
    )

    text = text.lstrip("@#")

    text = strip_latin_accents(text)
    text = PUNCT_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()

    return text, is_web


# ============================================================
# LEGAL FORM HANDLING
# ============================================================

def canonicalize_legal(text: str) -> str:
    """
    Canonicalize multi-word legal forms before token-level mapping.
    """
    text = text.strip()

    if not text:
        return ""

    # Longest phrases first.
    for phrase, replacement in sorted(
        LEGAL_PHRASES.items(),
        key=lambda x: len(x[0]),
        reverse=True,
    ):
        text = re.sub(
            rf"\b{re.escape(phrase)}\b",
            replacement,
            text,
        )

    tokens = text.split()

    converted = []

    for token in tokens:
        converted.append(LEGAL.get(token, token))

    return " ".join(converted)


def find_legal_form(tokens: list[str]) -> str:
    """
    Find the first canonical legal form in the normalized name.
    """
    for token in tokens:
        if token in LEGAL.values():
            return token

    return ""


# ============================================================
# NAME NORMALIZATION
# ============================================================

def norm_name(raw: object):
    """
    Normalize a business name.

    Returns:
        (
            name_norm,
            name_core,
            legal_form,
            name_compact,
            name_alt,
            is_web,
            script,
        )
    """
    original = "" if raw is None else str(raw)
    script = script_of(original)
    
    transliterated = transliterate_text(original)

    website_text, is_web = website_cleanup(transliterated)

    text = website_text

    # Rename marker handling.
    name_alt = ""

    rename_patterns = [
        r"\bformerly\s+known\s+as\b",
        r"\bformerly\b",
        r"\bpreviously\s+known\s+as\b",
        r"\bpreviously\b",
        r"\btrading\s+as\b",
        r"\bt/?a\b",
    ]

    for pattern in rename_patterns:
        match = re.search(pattern, text)

        if match:
            alt = text[match.end():].strip()
            text = text[:match.start()].strip()

            if alt:
                # Normalize the former name using the same legal-form
                # rules as the current business name.
                alt = canonicalize_legal(alt)

                # Remove legal-form tokens from name_alt.
                alt_tokens = [
                    token
                    for token in alt.split()
                    if token not in LEGAL.values()
                ]

                name_alt = " ".join(alt_tokens)

            break

    text = canonicalize_legal(text)

    tokens = text.split()

    legal_form = find_legal_form(tokens)

    # Full normalized name retains legal words.
    name_norm = " ".join(tokens)

    # Core removes legal forms, professional suffixes and stop words.
    core_tokens = []

    for token in tokens:
        if token in LEGAL.values():
            continue

        if token in PROFESSIONAL_SUFFIXES:
            continue

        if token in STOP_WORDS:
            continue

        core_tokens.append(token)

    name_core = " ".join(core_tokens)

    # Compact key is useful for exact/near-exact matching.
    name_compact = name_core.replace(" ", "")

    return (
        name_norm,
        name_core,
        legal_form,
        name_compact,
        name_alt,
        int(is_web),
        script,
    )


# ============================================================
# ADDRESS HELPERS
# ============================================================

def normalize_address_tokens(tokens: list[str]) -> list[str]:
    """
    Canonicalize address tokens.
    """
    out = []

    for token in tokens:
        out.append(ADDR_ABBR.get(token, token))

    return out


def find_state(tokens: list[str]) -> tuple[str, int | None]:
    """
    Return canonical state and token index.
    """
    # Check two-word states first.
    for i in range(len(tokens) - 1):
        phrase = f"{tokens[i]} {tokens[i + 1]}"

        if phrase in STATE_ALIASES:
            return STATE_ALIASES[phrase].upper(), i

    for i, token in enumerate(tokens):
        if token in STATE_ALIASES:
            return STATE_ALIASES[token].upper(), i

    return "", None


def find_city(tokens: list[str], state_index: int | None) -> str:
    """
    Hand-written city alias lookup only.

    No external city database.
    """
    # Prefer phrases immediately before state.
    if state_index is not None:
        for width in (3, 2, 1):
            start = state_index - width

            if start < 0:
                continue

            phrase = " ".join(tokens[start:state_index])

            if phrase in CITY_ALIASES:
                return CITY_ALIASES[phrase]

    # Fallback: search the complete token sequence.
    for width in (3, 2, 1):
        for i in range(len(tokens) - width + 1):
            phrase = " ".join(tokens[i:i + width])

            if phrase in CITY_ALIASES:
                return CITY_ALIASES[phrase]

    return ""


def is_pobox_context(tokens: list[str], index: int) -> bool:
    """
    Detect whether a number belongs to PO Box / PMB context.
    """
    start = max(0, index - 3)

    previous = tokens[start:index]

    if "pmb" in previous:
        return True

    if "po" in previous and "box" in previous:
        return True

    if "post" in previous and "office" in previous and "box" in previous:
        return True

    return False


def number_from_token(token: str) -> str | None:
    """
    Extract numeric component from:
        920
        724-
        10018C
    """
    token = token.strip()

    if token.isdigit():
        return str(int(token))

    match = MIXED_NUMBER_RE.fullmatch(token)

    if match:
        digits = re.match(r"\d+", token)
        return str(int(digits.group(0)))

    return None


def extract_address_numbers(
    tokens: list[str],
    state_index: int | None,
) -> tuple[list[str], str]:
    """
    Return:
        unique address numbers,
        first likely house number.

    PO Box / PMB numbers are ignored.
    """
    numbers_in_order = []

    for i, token in enumerate(tokens):
        number = number_from_token(token)

        if number is None:
            continue

        if is_pobox_context(tokens, i):
            continue

        numbers_in_order.append(number)

    unique = sorted(
        set(numbers_in_order),
        key=lambda x: (len(x), int(x)),
    )

    # First number in address order is the most useful house-number
    # candidate. Do not use the sorted list for this.
    house_number = numbers_in_order[0] if numbers_in_order else ""

    return unique, house_number


def find_postcode(
    tokens: list[str],
    state_index: int | None,
) -> str:
    """
    Detect postcode conservatively.

    Rules:
    - 6-digit tokens are accepted.
    - 5-digit tokens are accepted when at the end or adjacent
      to the state.
    - Avoid treating arbitrary 5-digit street numbers as postcodes.
    """
    candidates = []

    for i, token in enumerate(tokens):
        if not token.isdigit():
            continue

        if len(token) == 6:
            candidates.append(token)

        elif len(token) == 5:
            if i == len(tokens) - 1:
                candidates.append(token)

            if state_index is not None:
                if abs(i - state_index) <= 1:
                    candidates.append(token)

    if not candidates:
        return ""

    return candidates[-1]


# ============================================================
# ADDRESS NORMALIZATION
# ============================================================

def norm_addr(raw: object):
    """
    Normalize an address.

    Returns:
        (
            addr_norm,
            postcode,
            addr_numbers,
            city,
            state,
            house_number,
        )
    """
    text = clean(raw)

    if not text:
        return "", "", "", "", "", ""

    tokens = text.split()

    tokens = [
    token
    for token in tokens
    if token.casefold() not in NULLS
    and token.casefold() != "<null>"
]

    # Address abbreviations.
    tokens = normalize_address_tokens(tokens)

    # Remove common address labels while preserving numbers.
    cleaned_tokens = []

    i = 0

    while i < len(tokens):
        token = tokens[i]

        # "no 12" -> keep 12, remove "no"
        if token == "no":
            i += 1
            continue

        # PMB / PO box labels remain so the number extractor can
        # recognize and ignore their associated number.
        cleaned_tokens.append(token)

        i += 1

    tokens = cleaned_tokens

    state, state_index = find_state(tokens)

    city = find_city(tokens, state_index)

    postcode = find_postcode(tokens, state_index)

    numbers, house_number = extract_address_numbers(
        tokens,
        state_index,
    )

    addr_norm = " ".join(tokens)

    addr_numbers = " ".join(numbers)

    return (
        addr_norm,
        postcode,
        addr_numbers,
        city,
        state,
        house_number,
    )


# ============================================================
# DATAFRAME NORMALIZATION
# ============================================================

OUTPUT_COLUMNS = [
    "name_norm",
    "name_core",
    "legal_form",
    "addr_norm",
    "postcode",
    "addr_numbers",
    "city",
    "state",
    "script",
    "name_compact",
    "name_alt",
    "is_web",
    "house_number",
]


def normalize_row(row: dict) -> dict:
    name = row.get("name", row.get("name_raw", ""))
    address = row.get("address", row.get("addr_raw", ""))

    (
        name_norm,
        name_core,
        legal_form,
        name_compact,
        name_alt,
        is_web,
        script,
    ) = norm_name(name)

    (
        addr_norm,
        postcode,
        addr_numbers,
        city,
        state,
        house_number,
    ) = norm_addr(address)

    return {
        "name_norm": name_norm,
        "name_core": name_core,
        "legal_form": legal_form,
        "addr_norm": addr_norm,
        "postcode": postcode,
        "addr_numbers": addr_numbers,
        "city": city,
        "state": state,
        "script": script,
        "name_compact": name_compact,
        "name_alt": name_alt,
        "is_web": is_web,
        "house_number": house_number,
    }


def _normalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    Worker function for multiprocessing.
    """
    records = chunk.to_dict("records")

    output = [
        normalize_row(row)
        for row in records
    ]

    return pd.DataFrame(
        output,
        columns=OUTPUT_COLUMNS,
        index=chunk.index,
    )


def normalize_records(
    df: pd.DataFrame,
    workers: int | None = None,
    chunksize: int = 100_000,
    step: int | None = None,
) -> pd.DataFrame:
    """
    Normalize a complete dataframe.

    Supports both:
        name / address

    and:
        name_raw / addr_raw

    Extra source columns are preserved by the caller if needed.
    """

    if step is not None:
        chunksize = step

    if "name" not in df.columns and "name_raw" not in df.columns:
        raise ValueError(
            "Input dataframe must contain 'name' or 'name_raw'"
        )

    if "address" not in df.columns and "addr_raw" not in df.columns:
        raise ValueError(
            "Input dataframe must contain 'address' or 'addr_raw'"
        )

    if df.empty:
        out = df.copy()
        for column in OUTPUT_COLUMNS:
            out[column] = pd.Series(dtype="object")
        return out

    if workers is None:
        cpu_count = os.cpu_count() or 1
        workers = max(1, min(cpu_count // 2, 20))

    chunks = [
        df.iloc[start:start + chunksize]
        for start in range(0, len(df), chunksize)
    ]

    if workers <= 1 or len(chunks) == 1:
        parts = [
            _normalize_chunk(chunk)
            for chunk in chunks
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=workers
        ) as executor:
            parts = list(
                executor.map(
                    _normalize_chunk,
                    chunks,
                )
            )

    normalized = pd.concat(parts, axis=0).reset_index(drop=True)
    out = df.reset_index(drop=True).copy()

    for column in normalized.columns:
        out[column] = normalized[column].values

    return out


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize business entity records."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input parquet file",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output parquet file",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes",
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=100_000,
        help="Rows per worker chunk",
    )

    args = parser.parse_args()

    df = pd.read_parquet(args.input)

    result = normalize_records(
        df,
        workers=args.workers,
        chunksize=args.chunksize,
    )

    result.to_parquet(
        args.output,
        index=False,
    )

    print(f"Input rows : {len(df):,}")
    print(f"Output rows: {len(result):,}")
    print(f"Output file: {args.output}")


if __name__ == "__main__":
    main()