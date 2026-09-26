"""Checks for additional recall passes in candidate generation."""
import pandas as pd

from ber.blocking import generate_candidates


def test_address_anchor_recovers_different_names_and_partial_numbers():
    """A shared house component and street word can link a renamed record."""
    norm = pd.DataFrame({
        "rid": [10_000_000_001, 20_000_000_001], "src": [1, 2],
        "country": ["Example", "Example"],
        "name_norm": ["himalayan vidyalaya", "veoveradrex"],
        "name_core": ["himalayan vidyalaya", "veoveradrex"],
        "addr_norm": ["8 4 367 178 vinayakarao nagar balangar",
                      "8 4 367 178 balangar vinayakarao"],
        "addr_numbers": ["4 8 178 367", "8 178 367"],
    })
    found = generate_candidates(norm)
    assert len(found) == 1
    assert found.iloc[0]["p_addr_word"] == 1


def test_address_words_rescue_missing_number_and_changed_name():
    """Two shared address words can link a trade name even without house digits."""
    norm = pd.DataFrame({
        "rid": [10_000_000_001, 20_000_000_001], "src": [1, 2],
        "country": ["Example", "Example"],
        "name_norm": ["himalayan vidyalaya", "veoveradrex"],
        "name_core": ["himalayan vidyalaya", "veoveradrex"],
        "addr_norm": ["vinayakarao nagar balangar", "balangar vinayakarao"],
        "addr_numbers": ["", ""],
    })
    found = generate_candidates(norm)
    assert len(found) == 1
    assert found.iloc[0]["p_addr_words"] == 1
