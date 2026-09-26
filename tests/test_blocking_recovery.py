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


def test_name_word_plus_number_links_common_name_word():
    """A shared common name word tied to the same house number links a noisy renamed record."""
    norm = pd.DataFrame({
        "rid": [10_000_000_001, 20_000_000_001], "src": [1, 2],
        "country": ["Example", "Example"],
        "name_norm": ["murray auto services", "services center"],
        "name_core": ["murray auto services", "services center"],
        "addr_norm": ["724 nibley view court", "724 millcreek"],
        "addr_numbers": ["724", "724"],
    })
    found = generate_candidates(norm)
    assert len(found) == 1 and found.iloc[0]["p_name_num"] == 1


def test_s1_chunking_gives_same_candidates():
    """Processing S1 in chunks must not change the candidate set."""
    rng = __import__("numpy").random.default_rng(0)
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]
    n = 60
    norm = pd.DataFrame({
        "rid": [10_000_000_000 + i for i in range(n)] + [20_000_000_000 + i for i in range(n)],
        "src": [1] * n + [2] * n, "country": ["Example"] * (2 * n),
        "name_core": [" ".join(rng.choice(words, 2)) for _ in range(2 * n)],
        "addr_norm": [f"{rng.integers(1, 9)} {' '.join(rng.choice(words, 3))}" for _ in range(2 * n)],
    })
    norm["name_norm"] = norm["name_core"]
    norm["addr_numbers"] = norm["addr_norm"].str.split().str[0]
    key = ["s1_rid", "cand_rid"]
    whole = generate_candidates(norm).sort_values(key).reset_index(drop=True)
    chunked = generate_candidates(norm, s1_chunk=7).sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(whole, chunked)
