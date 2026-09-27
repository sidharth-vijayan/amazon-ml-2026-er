"""Directional checks for pair features and optional normalization columns."""
import numpy as np
import pandas as pd

from ber.features import compute_features


def test_feature_directions_and_missing_values():
    """An exact name and address should score above an unrelated candidate."""
    s1 = 10_000_000_001
    c1, c2 = 20_000_000_001, 30_000_000_001
    norm = pd.DataFrame({
        "rid": [s1, c1, c2], "src": [1, 2, 3],
        "name_norm": ["jex first focus", "jex first", "other shop"],
        "name_core": ["jex first focus", "jex first", "other shop"],
        "legal_form": ["ltd", "ltd", ""],
        "addr_norm": ["53 main rd paris", "53 main rd paris", ""],
        "addr_numbers": ["53", "53", ""],
        "postcode": ["", "", ""], "state": ["", "", ""],
        "script": ["LATIN", "LATIN", "LATIN"],
    })
    cands = pd.DataFrame({"s1_rid": [s1, s1], "cand_rid": [c1, c2],
                          "p_name": [1, 0], "block_score": [0.9, 0.2]})
    f = compute_features(cands, norm, step=1)
    assert f.loc[0, "f_name_core_tset"] > f.loc[1, "f_name_core_tset"]
    assert f.loc[0, "f_cand_words_in_s1"] == 1
    assert f.loc[0, "f_num_jaccard"] == 1
    assert f.loc[1, "f_cand_addr_empty"] == 1
    assert f.loc[0, "f_legal_status"] == 1
    assert f.loc[1, "f_legal_status"] == -1
    assert f.loc[0, "f_block_rank"] == 1
    assert all(np.issubdtype(f[c].dtype, np.number) for c in f if c.startswith("f_"))


def test_alt_name_and_optional_columns():
    """Alternate names can rescue a dissimilar primary name without optional columns."""
    norm = pd.DataFrame({"rid": [10_000_000_001, 20_000_000_001], "src": [1, 2],
                         "name_norm": ["best infotech", "dovacira"],
                         "name_alt": ["", "best infotech"]})
    cands = pd.DataFrame({"s1_rid": [10_000_000_001],
                          "cand_rid": [20_000_000_001], "block_score": [0.1]})
    f = compute_features(cands, norm)
    assert f.loc[0, "f_name_norm_ratio"] == 100
    assert "f_addr_norm_tset" not in f


def test_number_nesting_and_first_token_change():
    """Number equality, nesting and missingness stay distinct; only first name token changes."""
    base = 10_000_000_001
    candidates = [20_000_000_001, 20_000_000_002, 20_000_000_003, 20_000_000_004]
    norm = pd.DataFrame({
        "rid": [base, *candidates], "src": [1, 2, 2, 2, 2],
        "name_core": ["alpha bakery", "beta bakery", "alpha bakery",
                      "beta cafe", "alpha bakery"],
        "addr_numbers": ["53 7", "7 53", "53 7 21", "99", ""],
    })
    cands = pd.DataFrame({"s1_rid": [base] * 4, "cand_rid": candidates})
    f = compute_features(cands, norm, step=2)
    assert f["f_num_exact"].tolist() == [1, 0, 0, 0]
    assert f["f_num_nested"].tolist() == [1, 1, 0, 0]
    assert f["f_num_min_diff"].tolist() == [-1, 14, 46, -1]
    assert f["f_name_first_token_only_diff"].tolist() == [1, 0, 0, 0]


def test_small_name_edit_and_shifted_house_number():
    """One altered name token and a shifted house number get explicit signals."""
    base, candidate = 10_000_000_011, 20_000_000_011
    norm = pd.DataFrame({"rid": [base, candidate], "src": [1, 2],
                         "name_core": ["orbis resorts group", "orbiz resorts group"],
                         "addr_numbers": ["1 3037", "1 3044"]})
    cands = pd.DataFrame({"s1_rid": [base], "cand_rid": [candidate]})
    f = compute_features(cands, norm)
    assert f.loc[0, "f_name_one_token_edit_1_2"] == 1
    assert f.loc[0, "f_name_first_token_only_diff"] == 1
    assert f.loc[0, "f_num_min_diff"] == 7


def test_optional_name_rarity_and_exact_phonetic_match():
    """Rare S1 names and exact phonetic keys are exposed when requested."""
    s1, other, cand = 10_000_000_001, 10_000_000_002, 20_000_000_001
    norm = pd.DataFrame({"rid": [s1, other, cand], "src": [1, 1, 2],
                         "name_core": ["rare clinic", "common clinic", "rare clinic"],
                         "name_phon": ["rr klnk", "kmn klnk", "rr klnk"]})
    cands = pd.DataFrame({"s1_rid": [s1], "cand_rid": [cand]})
    result = compute_features(cands, norm, with_name_rarity=True)
    assert result.loc[0, "f_phon_exact"] == 1
    assert result.loc[0, "f_s1_name_chars"] == len("rare clinic")
    assert result.loc[0, "f_s1_name_rarity"] > 0
    assert result.loc[0, "f_s1_phon_rarity"] > 0


def test_optional_s1_address_popularity():
    """A candidate address used by another S1 has a larger S1 count."""
    s1, other, cand = 10_000_000_001, 10_000_000_002, 20_000_000_001
    norm = pd.DataFrame({"rid": [s1, other, cand], "src": [1, 1, 2],
                         "addr_norm": ["53 main road", "53 main road", "53 main road"]})
    cands = pd.DataFrame({"s1_rid": [s1], "cand_rid": [cand]})
    result = compute_features(cands, norm, with_addr_context=True)
    assert result.loc[0, "f_s1_addr_s1_count"] == 2
    assert result.loc[0, "f_cand_addr_s1_count"] == 2
