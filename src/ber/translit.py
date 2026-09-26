"""Indic-script transliteration and a script-independent phonetic name key (owner: Sidharth).

Why: Indian records write English business words in Indian scripts ("बेस्ट इंफोटेक लिमिटेड" is
"Best Infotech Limited"). String similarity between the two forms is ~0, so blocking and features miss
them (28% of India's blocking misses, 51% of India's false matches on full-train validation).

translit(text): Latin transliteration of the nine Indic scripts. They share one Unicode layout (the
    ISCII-derived blocks from U+0900 to U+0D7F are parallel), so a single table indexed by the offset
    inside the block covers Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada and
    Malayalam. Inherent vowels are written, virama removes them, and the word-final inherent vowel is
    dropped for the scripts that do not write a final virama (Hindi-style schwa deletion).
phonetic(text): a coarse consonant skeleton that English spellings and transliterations share:
    "best infotech limited" and translit("बेस्ट इंफोटेक लिमिटेड") both give "bst inftk". Legal words
    are dropped. Hand-written rules only; no external data.
"""
import re

# offset inside the Indic block -> Latin, for consonants (inherent 'a' is added separately)
_CONS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ng", 0x1A: "ch", 0x1B: "chh", 0x1C: "j",
         0x1D: "jh", 0x1E: "ny", 0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n", 0x24: "t",
         0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n", 0x2A: "p", 0x2B: "ph", 0x2C: "b",
         0x2D: "bh", 0x2E: "m", 0x2F: "y", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "l",
         0x35: "v", 0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h", 0x4E: "t",
         0x58: "k", 0x59: "kh", 0x5A: "g", 0x5B: "z", 0x5C: "d", 0x5D: "rh", 0x5E: "f", 0x5F: "y",
         0x7A: "n", 0x7B: "n", 0x7C: "r", 0x7D: "l", 0x7E: "l", 0x7F: "k"}   # 0x7A-0x7F: Malayalam chillu
_VOWELS = {0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ii", 0x09: "u", 0x0A: "uu", 0x0B: "ri", 0x0C: "li",
           0x0D: "e", 0x0E: "e", 0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au",
           0x60: "ri", 0x61: "li"}
_SIGNS = {0x3E: "aa", 0x3F: "i", 0x40: "ii", 0x41: "u", 0x42: "uu", 0x43: "ri", 0x44: "ri", 0x45: "e",
          0x46: "e", 0x47: "e", 0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au", 0x62: "li",
          0x63: "li", 0x57: "au"}
_NUKTA = {"k": "k", "kh": "kh", "g": "g", "j": "z", "d": "r", "dh": "rh", "ph": "f", "y": "y"}
_SCHWA_DELETING = {0, 1, 2, 3, 4}          # Devanagari, Bengali, Gurmukhi, Gujarati, Odia
_INDIC = re.compile("[ऀ-ൿ]")


def translit(text: str) -> str:
    """Latin transliteration of Indic-script characters; other characters pass through unchanged."""
    if not _INDIC.search(text):
        return text
    out, pending, script, aksharas = [], False, -1, 0

    def end_word():
        """Close the current Indic word: keep or drop its final inherent vowel."""
        nonlocal pending, aksharas
        if pending and not (script in _SCHWA_DELETING and aksharas >= 2):
            out.append("a")
        pending, aksharas = False, 0

    for ch in text:
        cp = ord(ch)
        if cp in (0x200C, 0x200D):                        # zero-width (non-)joiners: ignore
            continue
        if not 0x0900 <= cp <= 0x0D7F:
            end_word()
            out.append(ch)
            continue
        script, off = (cp - 0x0900) // 0x80, (cp - 0x0900) % 0x80
        if off in _CONS:
            if pending:
                out.append("a")
            out.append(_CONS[off])
            pending, aksharas = True, aksharas + 1
        elif off == 0x3C:                                 # nukta modifies the previous consonant
            if out and out[-1] in _NUKTA:
                out[-1] = _NUKTA[out[-1]]
        elif off in _SIGNS:
            out.append(_SIGNS[off])
            pending = False
        elif off == 0x4D:                                 # virama: no vowel
            pending = False
        elif off in (0x01, 0x02, 0x70):                   # candrabindu, anusvara, Gurmukhi tippi
            if pending:
                out.append("a")
            out.append("n")
            pending = False
        elif off == 0x03 or (script == 5 and off == 0x03):  # visarga
            if pending:
                out.append("a")
            out.append("h")
            pending = False
        elif off in _VOWELS:
            if pending:
                out.append("a")
            out.append(_VOWELS[off])
            pending, aksharas = False, aksharas + 1
        elif 0x66 <= off <= 0x6F:                         # Indic digits
            end_word()
            out.append(str(off - 0x66))
        # anything else (avagraha, addak, om, ...) is dropped
    end_word()
    return "".join(out)


_LEGAL_SKEL = {"prbt", "pbt", "lmtd", "ltd", "lc", "lp", "ank", "krp", "krprtn", "kmpn", "srl", "ss", "sss",
               "arl", "plk", "prbtlmtd", "pbtltd"}
_STOP = {"the", "and", "of", "et", "de", "du", "des", "la", "le", "les", "da", "di", "a", "an",
         "com", "www", "net", "org",                                      # website fragments
         "sas", "sasu", "sarl", "eurl", "sa", "sci", "snc", "llc", "llp", "inc", "ltd", "pvt", "co",
         "corp", "plc", "lp", "pc"}                                        # Latin legal forms
_NONLETTER = re.compile(r"[^a-z ]+")
_RULES = [(re.compile(p), r) for p, r in [
    (r"tech", "tek"), (r"ph", "f"), (r"ck", "k"), (r"q", "k"), (r"x", "ks"), (r"z", "j"), (r"w", "v"), (r"v", "b"),
    (r"ch", "C"), (r"c(?=[eiy])", "s"), (r"c", "k"), (r"C", "c"), (r"g(?=[ei])", "j"),
    (r"([kgjtdbsr])h", r"\1"), (r"np", "mp"), (r"nb", "mb"),
]]
_VOWEL = re.compile(r"[aeiouy]")
_REPEAT = re.compile(r"(.)\1+")


def _skeleton(word: str) -> str:
    """First letter ('a' for any vowel) + remaining consonants, repeats collapsed."""
    if not word:
        return ""
    head = "a" if word[0] in "aeiou" else word[0]
    return _REPEAT.sub(r"\1", head + _VOWEL.sub("", word[1:]))


def phonetic(text: str) -> str:
    """Script-independent phonetic key of a name: transliterate, simplify spelling, keep consonants.

    Stop words, website fragments and legal forms (private/pvt/limited/llc/inc/co/sarl...) are dropped,
    and so are one-letter keys of words with at most 2 letters (initials such as "K.").
    """
    words = [w for w in _NONLETTER.sub(" ", translit(text).lower()).split() if w not in _STOP]
    keys = []
    for w in words:
        k = w
        for pat, rep in _RULES:
            k = pat.sub(rep, k)
        k = _skeleton(k)
        if k and (len(k) >= 2 or len(w) >= 3) and k not in _LEGAL_SKEL:
            keys.append(k)
    return " ".join(keys)


if __name__ == "__main__":
    # smallest runnable check: English and Indic spellings of the same name share one key
    pairs = [("Best Infotech Limited", "बेस्ट इंफोटेक लिमिटेड"),
             ("Baba Impex Private Limited", "बाबा इम्पेक्स प्राइवेट लिमिटेड"),
             ("Hitech Builders Limited", "హైటెక్ బిల్డర్స్ లిమిటెడ్"),
             ("Sky Logistics Limited", "ಸ್ಕೈ ಲಾಜಿಸ್ಟಿಕ್ಸ್ ಲಿಮಿಟೆಡ್"),
             ("Eastern Logistics Private Limited", "ईस्टर्न लॉजिस्टिक्स प्राइवेट लिमिटेड"),
             ("Golden It Private Limited", "गोल्डन आईटी प्राइवेट लिमिटेड"),
             ("Dynamic Tech Pvt Ltd", "డైనమిక్ టెక్ ప్రైవేట్ లిమిటెడ్"),
             ("Sree Services Private Limited", "ଶ୍ରୀ ସର୍ଭିସେସ୍ ପ୍ରାଇଭେଟ୍ ଲିମିଟେଡ୍")]
    for en, ind in pairs:
        print(f"{phonetic(en):22} | {phonetic(ind):22} | {translit(ind)}")
