"""Tests for blocking v1 passes and output contract."""

from pathlib import Path

import numpy as np
import pandas as pd

from ber.blocking import (
    PASSES,
    _classify_truth_coverage,
    _load_embedding_pass,
    _diagnostic_summary,
    generate_candidates,
)
from ber.evaluate import blocking_report


def _base_rows():
    rows = [
        # S1 rows. Repeated names provide enough corpus for min_df=2 on tiny TF-IDF tests.
        (1_000_000_001, 1, "US", "Blue House", "10 Main Street, Boston", "10"),
        (1_000_000_002, 1, "US", "Alpha Medical", "22 Oak Road, Austin", "22"),
        # Distinct S1 business but shares the "Alpha Medical" character trigrams,
        # giving the required min_df=2 vectorizer vocabulary on a tiny corpus.
        (1_000_000_006, 1, "US", "Alpha Medical Group", "44 Walnut Road, Austin", "44"),
        (1_000_000_003, 1, "US", "Best Infotech", "5301 MG Road, Pune", "5301"),
        (1_000_000_004, 1, "US", "Green Tools", "77 Pine Street, Miami", "77"),
        # Reverse word order -> p_core.
        (2_000_000_001, 2, "US", "House Blue", "88 Other Street, Boston", "88"),
        # Shares Alpha token -> p_tok.
        (2_000_000_002, 2, "US", "Alpha Dental", "99 Cedar Road, Austin", "99"),
        # Same address numbers -> p_addr.
        (2_000_000_003, 2, "US", "Dovacira", "5301 MG Road, Pune", "5301"),
        # Compact exact name.
        (2_000_000_004, 2, "US", "Best Infotech", "1 Random Place, Pune", "1"),
        # Name char typo -> p_name_tfidf.
        (2_000_000_005, 2, "US", "Alphaa Medical", "123 Random Place", "123"),
        # Address typo -> p_addr_tfidf.
        (2_000_000_006, 2, "US", "Unrelated Trade", "22 Oakk Road Austin", "22"),
        # Repeated/common candidate strings, also gives char trigrams enough support.
        (2_000_000_007, 2, "US", "Alpha Medical Center", "22 Oak Road, Austin", "22"),
        (2_000_000_008, 2, "US", "Green Tools Inc", "77 Pine Street, Miami", "77"),
        # France must stay separate from US.
        (1_000_000_005, 1, "France", "Atelier Bleu", "10 Rue Victor Hugo, Lyon", "10"),
        (2_000_000_009, 2, "France", "Atelier Bleu", "10 Rue Victor Hugo, Lyon", "10"),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "rid",
            "src",
            "country",
            "name_core",
            "addr_norm",
            "addr_numbers",
        ],
    ).assign(
        name_norm=lambda x: x["name_core"],
        name_compact=lambda x: x["name_core"].str.replace(r"\s+", "", regex=True),
        addr_street=lambda x: x["addr_norm"],
    )


def test_output_contract_and_legacy_passes():
    norm = _base_rows()
    c = generate_candidates(
        norm,
        max_block=200,
        max_df=50,
        name_top_k=5,
        name_forward_k=20,
        addr_top_k=3,
        compact_max_block=200,
        top_k=40,
        step=100,
        sparse_query_chunk=8,
    )
    expected = {"s1_rid", "cand_rid", *PASSES, "block_score"}
    assert expected.issubset(c.columns)
    assert c["s1_rid"].dtype == np.int64
    assert c["cand_rid"].dtype == np.int64
    assert all(str(c[p].dtype) == "int8" for p in PASSES)
    assert c["block_score"].dtype == np.float32
    assert c[["s1_rid", "cand_rid"]].duplicated().sum() == 0

    pair = c.set_index(["s1_rid", "cand_rid"])
    assert pair.loc[(1_000_000_001, 2_000_000_001), "p_core"] == 1
    assert pair.loc[(1_000_000_002, 2_000_000_002), "p_tok"] == 1
    assert pair.loc[(1_000_000_003, 2_000_000_003), "p_addr"] == 1


def test_new_name_and_compact_passes():
    c = generate_candidates(
        _base_rows(),
        top_k=40,
        step=100,
        sparse_query_chunk=8,
    )
    pair = c.set_index(["s1_rid", "cand_rid"])
    # Simulate normalize.py removing spaces/punctuation from a website/handle form.
    # The pair itself is guaranteed to have identical name_compact keys in this hand-made
    # normalized table.
    compact_norm = _base_rows()
    compact_norm.loc[compact_norm["rid"] == 2_000_000_004, "name_compact"] = "BestInfotech"
    c2 = generate_candidates(compact_norm, top_k=40, step=100, sparse_query_chunk=8)
    pair2 = c2.set_index(["s1_rid", "cand_rid"])
    assert pair2.loc[(1_000_000_003, 2_000_000_004), "p_compact"] == 1
    assert pair.loc[(1_000_000_002, 2_000_000_005), "p_name_tfidf"] == 1


def test_address_tfidf_pass():
    c = generate_candidates(
        _base_rows(),
        top_k=40,
        step=100,
        sparse_query_chunk=8,
    )
    pair = c.set_index(["s1_rid", "cand_rid"])
    assert pair.loc[(1_000_000_002, 2_000_000_006), "p_addr_tfidf"] == 1


def test_country_isolation():
    c = generate_candidates(_base_rows(), top_k=40, step=100, sparse_query_chunk=8)
    pairs = set(map(tuple, c[["s1_rid", "cand_rid"]].to_numpy()))
    assert (1_000_000_001, 2_000_000_009) not in pairs
    assert (1_000_000_005, 2_000_000_001) not in pairs
    assert (1_000_000_005, 2_000_000_009) in pairs


def test_final_cap_is_respected():
    norm = _base_rows()
    # Add many exact compact matches for one S1. The block cap is deliberately high,
    # while the final candidate cap remains small.
    extra = pd.DataFrame(
        [
            (2_100_000_000 + i, 2, "US", "BestInfotech", "53 MG Road, Pune", "53")
            for i in range(30)
        ],
        columns=["rid", "src", "country", "name_core", "addr_norm", "addr_numbers"],
    ).assign(
        name_norm=lambda x: x["name_core"],
        name_compact=lambda x: x["name_core"],
        addr_street=lambda x: x["addr_norm"],
    )
    norm = pd.concat([norm, extra], ignore_index=True)

    c = generate_candidates(
        norm,
        top_k=7,
        compact_max_block=200,
        step=100,
        sparse_query_chunk=8,
    )
    counts = c.groupby("s1_rid").size()
    assert int(counts.max()) <= 7


def test_embedding_hook(tmp_path: Path, monkeypatch):
    path = tmp_path / "dev_cand_emb.parquet"
    path.touch()
    embedding_frame = pd.DataFrame(
        {
            "s1_rid": [1_000_000_001, 1_000_000_002],
            "cand_rid": [2_000_000_001, 2_000_000_006],
            "emb_rank": [1, 2],
            "emb_cos": [0.97, 0.82],
        }
    )
    monkeypatch.setattr(pd, "read_parquet", lambda _: embedding_frame)

    emb = _load_embedding_pass(path)
    assert len(emb) == 2
    assert emb["s1_rid"].dtype == np.int64
    assert emb["cand_rid"].dtype == np.int64
    assert np.isclose(emb["_cos"].iloc[0], 0.97)


def test_embedding_hook_integrates_into_candidates(tmp_path: Path, monkeypatch):
    path = tmp_path / "dev_cand_emb.parquet"
    path.touch()
    embedding_frame = pd.DataFrame(
        {
            "s1_rid": [1_000_000_001],
            "cand_rid": [2_000_000_006],
            "emb_rank": [1],
            "emb_cos": [0.99],
        }
    )
    monkeypatch.setattr(pd, "read_parquet", lambda _: embedding_frame)

    c = generate_candidates(
        _base_rows(),
        emb_path=path,
        top_k=40,
        step=100,
        sparse_query_chunk=8,
    )
    pair = c.set_index(["s1_rid", "cand_rid"])
    assert pair.loc[(1_000_000_001, 2_000_000_006), "p_emb"] == 1
    assert np.isclose(pair.loc[(1_000_000_001, 2_000_000_006), "block_score"], 0.99)


def test_empty_optional_columns_are_safe():
    norm = _base_rows().drop(columns=["name_compact", "addr_street"])
    c = generate_candidates(norm, top_k=40, step=100, sparse_query_chunk=8)
    assert not c.empty
    assert {"p_compact", "p_addr_tfidf"}.issubset(c.columns)


def test_blocking_report_compatible():
    norm = _base_rows()
    c = generate_candidates(norm, top_k=40, step=100, sparse_query_chunk=8)
    truth = pd.DataFrame(
        {
            "s1_rid": [1_000_000_001, 1_000_000_002],
            "cand_rid": [2_000_000_001, 2_000_000_002],
        }
    )
    s1_rids = norm.loc[norm["src"] == 1, "rid"].to_numpy(dtype=np.int64)
    report = blocking_report(c, truth, s1_rids)
    assert set(report) == {
        "pair_recall",
        "entities_fully_covered",
        "ceiling_f05",
        "cands_per_s1_mean",
        "cands_per_s1_p95",
        "cands_per_s1_max",
        "n_pairs",
    }
    assert 0.0 <= report["pair_recall"] <= 1.0


def test_miss_diagnosis_distinguishes_cap_removed_from_no_pass():
    raw_union = pd.DataFrame(
        {
            "s1_rid": [1, 1, 1],
            "cand_rid": [10, 11, 12],
            "p_core": [1, 0, 0],
            "p_tok": [0, 1, 0],
            "p_addr": [0, 0, 0],
            "p_name_tfidf": [0, 0, 1],
            "p_compact": [0, 0, 0],
            "p_addr_tfidf": [0, 0, 0],
            "p_emb": [0, 0, 0],
        }
    )
    final_candidates = raw_union.iloc[[0]].copy()
    truth = pd.DataFrame(
        {
            "s1_rid": [1, 1, 1, 1],
            "cand_rid": [10, 11, 12, 13],
        }
    )

    classified = _classify_truth_coverage(
        raw_union,
        final_candidates,
        truth,
        pass_names=PASSES,
    )
    got = classified.set_index("cand_rid")["miss_reason"].to_dict()
    assert got == {
        10: "recovered",
        11: "cap_removed",
        12: "cap_removed",
        13: "no_pass",
    }
    summary = _diagnostic_summary(classified, PASSES)
    assert summary["truth_pairs"] == 4
    assert summary["recovered"] == 1
    assert summary["cap_removed"] == 2
    assert summary["no_pass"] == 1
    assert summary["cap_removed_by_pass"]["p_tok"] == 1
    assert summary["cap_removed_by_pass"]["p_name_tfidf"] == 1

