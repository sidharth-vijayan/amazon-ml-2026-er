"""Checks for Indic transliteration and the phonetic name key."""
from ber.translit import phonetic, translit


def test_english_and_indic_spellings_share_a_key():
    """Devanagari, Telugu and Odia spellings of English business names map to the English key."""
    pairs = [("Best Infotech Limited", "बेस्ट इंफोटेक लिमिटेड"),
             ("Hitech Builders Limited", "హైటెక్ బిల్డర్స్ లిమిటెడ్"),
             ("Sree Services Private Limited", "ଶ୍ରୀ ସର୍ଭିସେସ୍ ପ୍ରାଇଭେଟ୍ ଲିମିଟେଡ୍")]
    for english, indic in pairs:
        assert phonetic(english) == phonetic(indic) != ""


def test_translit_leaves_latin_text_and_drops_final_schwa():
    """Latin text is unchanged; Hindi word-final inherent vowels are dropped, Telugu ones kept."""
    assert translit("Acme 42 Rd") == "Acme 42 Rd"
    assert translit("लिमिटेड") == "limited"
    assert translit("రామ") == "raama"


def test_phonetic_drops_legal_words_and_website_parts():
    """Legal forms and web fragments do not enter the key; glued website names stay close."""
    assert phonetic("Maison Lamicale SAS") == "msn lmkl"
    assert phonetic("maisonlamicalesas.com") == "msnlmkls"
    assert phonetic("Acme Pvt Ltd") == phonetic("Acme Private Limited") == phonetic("ACME")


def test_rename_note_uses_former_name():
    """'New formerly Old' keys on the former name (what S1 holds); a leading 'Formerly' is left alone."""
    from ber.normalize import _former_name
    assert _former_name("Wexjax formerly Horizon Mountain Securities LP") == "Horizon Mountain Securities LP"
    assert _former_name("Onyxquo formerly known as Vaia Inc") == "Vaia Inc"
    assert _former_name("Formerly Famous Pizza") == "Formerly Famous Pizza"
