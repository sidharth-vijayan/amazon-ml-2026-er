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


def test_compact_name_links_website_form():
    """A website-style name without spaces matches the spaced S1 name through p_compact."""
    norm = pd.DataFrame({
        "rid": [10_000_000_001, 20_000_000_001], "src": [1, 2],
        "country": ["Example", "Example"],
        "name_norm": ["best infotech", "bestinfotech"],
        "name_core": ["best infotech", "bestinfotech"],
        "addr_norm": ["", ""], "addr_numbers": ["", ""],
    })
    found = generate_candidates(norm)
    assert len(found) == 1 and found.iloc[0]["p_compact"] == 1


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


def test_cross_script_pair_ranked_by_address():
    """A Devanagari-name record at the identical address outranks a Latin look-alike elsewhere."""
    norm = pd.DataFrame({
        "rid": [10_000_000_001, 20_000_000_001, 20_000_000_002], "src": [1, 2, 2],
        "country": ["Example"] * 3,
        "name_norm": ["baba impex", "बाबा इम्पेक्स", "baba impex"],
        "name_core": ["baba impex", "बाबा इम्पेक्स", "baba impex"],
        "addr_norm": ["plot 5105 vinchurni road", "plot 5105 vinchurni road", "7788 harbour lane"],
        "addr_numbers": ["5105", "5105", "7788"],
        "script": ["LATIN", "DEVANAGARI", "LATIN"],
    })
    found = generate_candidates(norm, top_k=1)
    assert found["cand_rid"].tolist() == [20_000_000_001]


class _FakePruner:
    """Stand-in for a LightGBM pruner: scores a pair by its cheap block_score."""

    def feature_name(self):
        """The pruner reads only block_score."""
        return ["block_score"]

    def predict(self, frame, num_threads=0):
        """Higher block score -> higher pruner score."""
        return frame["block_score"].to_numpy() / 100.0


def test_inline_pruning_matches_post_hoc_selection(monkeypatch):
    """With nothing cut early, pruning inside the chunk loop keeps the same pairs as pruning afterwards."""
    import numpy as np
    import ber.blocking as blocking
    import ber.pruner as pruner
    rng = np.random.default_rng(1)
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]
    n = 80
    norm = pd.DataFrame({
        "rid": [10_000_000_000 + i for i in range(n)] + [20_000_000_000 + i for i in range(n)],
        "src": [1] * n + [2] * n, "country": ["Example"] * (2 * n),
        "name_core": [" ".join(rng.choice(words, 2)) for _ in range(2 * n)],
        "addr_norm": [f"{rng.integers(1, 9)} {' '.join(rng.choice(words, 3))}" for _ in range(2 * n)],
    })
    norm["name_norm"] = norm["name_core"]
    norm["addr_numbers"] = norm["addr_norm"].str.split().str[0]
    monkeypatch.setattr(pruner.lgb, "Booster", lambda model_file=None: _FakePruner())
    monkeypatch.setattr(pruner, "model_path", lambda tag: "unused")
    monkeypatch.setenv("BER_PRUNER_TAG", "fake")
    key = ["s1_rid", "cand_rid"]
    post = blocking.generate_candidates(norm, s1_chunk=9)[key].sort_values(key).reset_index(drop=True)
    monkeypatch.setenv("BER_PRUNER_INLINE", "1")
    monkeypatch.setenv("BER_PRUNER_INLINE_KEEP", "1000")
    inline = blocking.generate_candidates(norm, s1_chunk=9)[key].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(post, inline)


def test_two_hop_names_adds_empty_address_twin_of_a_same_source_candidate():
    """An empty-address S2 record with the exact name of an S2 candidate joins that S1; other sources,
    records with an address and existing pairs are left alone."""
    import numpy as np
    import pandas as pd

    from ber.blocking import PASSES, two_hop_names

    s1, anchor, twin, other_src, with_addr = 10_000_000_001, 20_000_000_001, 20_000_000_002, 30_000_000_003, 20_000_000_004
    norm = pd.DataFrame({
        "rid": [s1, anchor, twin, other_src, with_addr],
        "src": [1, 2, 2, 3, 2],
        "country": ["US"] * 5,
        "name_norm": ["eidson insight llc", "eidson insight l l c", "eidson insight l l c", "eidson insight l l c",
                      "eidson insight l l c"],
        "name_phon": ["adsn ansjt", "adsn ansjt", "adsn ansjt", "adsn ansjt", "adsn ansjt"],
        "addr_norm": ["2346 wesley landing rd", "2346 wesley landing rd", "", "", "9 other rd"],
        "script": ["latin"] * 5,
    })
    cands = pd.DataFrame({"s1_rid": [s1], "cand_rid": [anchor], **{p: [np.int8(1)] for p in PASSES},
                          "block_score": np.array([95.0], np.float32)})
    out = two_hop_names(cands, norm)
    added = out[out["p_two_hop_name"] == 1]
    assert added["cand_rid"].tolist() == [twin]
    assert added[PASSES].sum().sum() == 0 and 0 < added["block_score"].iloc[0] <= 60.01
    assert len(two_hop_names(out, norm)) == len(out)          # idempotent: nothing new the second time
