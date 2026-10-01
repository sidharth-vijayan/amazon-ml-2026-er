"""Smallest checks that fail if the metric, the decision layer or the end-to-end flow break.
Run: python -m pytest tests -q
"""
import os
import random
import subprocess
import sys

import numpy as np
import pandas as pd

from ber import decide
from ber.evaluate import blocking_report, macro_f05, per_entity_f05


def P(*pairs):
    return pd.DataFrame(pairs, columns=["s1_rid", "cand_rid"])


def test_f05_matches_problem_statement_example():
    truth = P((1, 20047), (1, 30812))
    pred = P((1, 20047), (1, 20193), (1, 30812))
    assert abs(macro_f05(pred, truth, [1]) - 0.7142857) < 1e-6


def test_f05_singletons_and_misses():
    truth = P((1, 21))                      # entity 1 has one match; entity 2 is a singleton
    assert macro_f05(P(), truth, [1, 2]) == 0.5              # miss 1 (0.0) + correct empty 2 (1.0)
    assert macro_f05(P((2, 22)), truth, [1, 2]) == 0.0       # false merge on singleton scores 0
    assert per_entity_f05(P((1, 21)), truth, [1])["f05"].iloc[0] == 1.0


def test_blocking_ceiling():
    truth = P((1, 21), (1, 22))
    rep = blocking_report(P((1, 21), (1, 99)), truth, [1])
    assert rep["pair_recall"] == 0.5 and rep["entities_fully_covered"] == 0.0


def test_decide_expected_f05():
    s = pd.DataFrame({"s1_rid": [1, 1, 1, 2, 3], "cand_rid": [21, 22, 23, 24, 25],
                      "prob": [0.99, 0.97, 0.02, 0.10, 0.95]})
    got = set(map(tuple, decide.expected_f05(s)[["s1_rid", "cand_rid"]].to_numpy()))
    assert got == {(1, 21), (1, 22), (3, 25)}                 # entity 2 is better predicted empty
    o = decide.one_to_one(pd.DataFrame({"s1_rid": [1, 2], "cand_rid": [21, 21], "prob": [0.4, 0.9]}))
    assert o["s1_rid"].tolist() == [2]


def _noisy(name: str, rnd: random.Random) -> str:
    toks = name.split()
    if rnd.random() < 0.3:
        rnd.shuffle(toks)
    out = " ".join(toks)
    if rnd.random() < 0.5:
        out = out.upper()
    if rnd.random() < 0.3 and len(out) > 5:
        i = rnd.randrange(len(out) - 1)
        out = out[:i] + out[i + 1] + out[i] + out[i + 2:]
    return out.replace("Private", "Pvt").replace("Limited", "Ltd")


def _write_split(root, split, n, rnd, countries):
    words = ["Acme", "Delta", "Nova", "Zen", "Bright", "Kappa", "Sai", "Om", "Vista", "Orion", "Lotus", "Peak"]
    kinds = ["Foods", "Traders", "Robotics", "Motors", "Media", "Textiles", "Logistics"]
    legal = ["Private Limited", "Inc", "LLC", "SARL", ""]
    rows = {1: [], 2: [], 3: []}
    gt = []
    nid = {1: 1000, 2: 5000, 3: 9000}
    for e in range(n):
        c = rnd.choice(countries)
        name = f"{rnd.choice(words)} {rnd.choice(words)}{e} {rnd.choice(kinds)} {rnd.choice(legal)}".strip()
        addr = f"{rnd.randint(1, 999)} Main Road, City{e % 7}, {c}Land {rnd.randint(100000, 999999)}"
        nid[1] += 1
        s1 = f"S1-{nid[1]}"
        rows[1].append((s1, name, addr, c))
        m = []
        for _ in range(rnd.choice([0, 1, 2, 3, 4])):
            src = rnd.choice([2, 3])
            nid[src] += 1
            eid = f"S{src}-{nid[src]}"
            rows[src].append((eid, _noisy(name, rnd), _noisy(addr, rnd) if rnd.random() < 0.8 else "null", c))
            m.append(eid)
        gt.append((s1, ",".join(m)))
    for src in (2, 3):                                     # distractors
        for _ in range(n // 3):
            nid[src] += 1
            rows[src].append((f"S{src}-{nid[src]}", f"{rnd.choice(words)} Other{nid[src]} {rnd.choice(kinds)}",
                              f"{rnd.randint(1, 999)} Side Street, Town", rnd.choice(countries)))
    d = root / "raw" / "student_resource" / "dataset" / split
    d.mkdir(parents=True)
    cols = ["entity_id", "business_name", "business_address", "country"]
    for src in (1, 2, 3):
        pd.DataFrame(rows[src], columns=cols).to_csv(d / f"{split}_source{src}.tsv", sep="\t", index=False)
    if split == "train":
        pd.DataFrame(gt, columns=["source1_entity_id", "matched_entity_ids"]).to_csv(
            d / "train_ground_truth.tsv", sep="\t", index=False)


def test_end_to_end_synthetic(tmp_path):
    rnd = random.Random(0)
    _write_split(tmp_path, "train", 3000, rnd, ["US", "India"])
    _write_split(tmp_path, "test", 800, rnd, ["US", "India", "France"])
    env = dict(os.environ, BER_DATA_DIR=str(tmp_path), BER_OUTPUT_DIR=str(tmp_path / "out"),
               BER_RESULTS=str(tmp_path / "results.jsonl"))
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], env=env, check=True, capture_output=True, text=True)
    run("ber.io_utils", "build", "--split", "train")
    run("ber.io_utils", "build", "--split", "test")
    r = run("ber.pipeline", "train", "--split", "train", "--tag", "t0")
    assert "best:" in r.stdout
    run("ber.pipeline", "predict", "--split", "test", "--tag", "t0")
    out = tmp_path / "out" / "test_t0"
    m = pd.read_csv(out / "matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
    c = pd.read_csv(out / "candidate_pairs.tsv", sep="\t", dtype=str, keep_default_na=False)
    s1 = pd.read_csv(tmp_path / "raw/student_resource/dataset/test/test_source1.tsv", sep="\t", dtype=str)
    assert list(m.columns) == ["source1_entity_id", "matched_entity_ids"]
    assert list(c.columns) == ["source1_entity_id", "candidate_entity_ids"]
    assert m["source1_entity_id"].tolist() == s1["entity_id"].tolist()
    for mm, cc in zip(m["matched_entity_ids"], c["candidate_entity_ids"]):
        ms = [x for x in mm.split(",") if x]
        assert len(ms) == len(set(ms)) and set(ms) <= set(cc.split(","))


def test_exact_expected_f05_matches_brute_force():
    """exact_ef_table equals the enumeration over all 2^m label outcomes."""
    import itertools
    p = np.array([[0.9, 0.6, 0.3, 0.05], [0.5, 0.5, 0.0, 0.0]])
    ef = decide.exact_ef_table(p)
    for row in range(len(p)):
        for k in range(p.shape[1] + 1):
            want = 0.0
            for lab in itertools.product([0, 1], repeat=p.shape[1]):
                w = np.prod([q if l else 1 - q for q, l in zip(p[row], lab)])
                g, tp = sum(lab), sum(lab[:k])
                want += w * ((1.0 if g == 0 else 0.0) if k == 0 else 1.25 * tp / (k + 0.25 * g))
            assert abs(ef[row, k] - want) < 1e-12
