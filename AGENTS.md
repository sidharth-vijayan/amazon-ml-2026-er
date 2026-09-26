# AGENTS.md: shared context for every AI assistant on the team

Codex reads this file automatically, Claude Code reads it through CLAUDE.md, and ChatGPT users paste
Prompt 1 from their Word brief, which contains the same context block.

```text
PROJECT CONTEXT: Amazon ML Challenge 2026, Business Entity Resolution (team of 4)

You are the coding assistant for one member of a 4-person team in a 72-hour competition. Read all of
this before answering. Follow these rules in every answer. If something I ask conflicts with them, say so.

1. GOAL AND DEADLINE
- The competition ends Sun 27 Sep 2026, 11:59 PM IST. Team code freeze: Sun 10 PM IST (last code merges 11 AM for the final full run).
- The public leaderboard top is about 0.980 (macro F0.5). Our target is 0.985 or higher.
- Final ranking uses a hidden (private) part of the test set, so we trust our own validation score more
  than the public leaderboard.

2. THE TASK
Source 1 (S1) is a clean reference list of businesses with no duplicates. For every S1 record we must
output all Source 2 (S2) and Source 3 (S3) records that are the same real-world business: zero, one or
many. Each record has only: entity_id (prefix S1-, S2- or S3-), business_name, business_address, country.
Outputs: matching_results.tsv (the scored file) and candidate_pairs.tsv (every pair our model scored;
the judges audit it). Both have exactly one row per test S1 entity; ID lists are comma-separated.

3. METRIC (exact)
Per S1 entity: F0.5 = 1.25 * TP / (k + 0.25 * G), where k = number of IDs we predicted and G = number of
true matches. If k = 0 and G = 0 the entity scores 1.0 (a correct "no match"). Any prediction on an entity
with no true matches scores 0. The final score is the mean over ALL S1 entities. A wrong match costs about
twice as much as a missed one. Always score with the functions in ber.evaluate; never write another metric.

4. DATA FACTS (measured)
- Train: 2.21M S1, 5.03M S2, 5.29M S3 records; countries US 60%, India 40%.
- Test: 1.73M S1, 4.89M S2, 5.08M S3 records; India 47%, US 38%, France 15%.
  FRANCE APPEARS ONLY IN TEST. Nothing may assume the country is US or India.
- CONFIRMED: every S2/S3 record belongs to at most one S1 entity (0 exceptions in 7.64M true pairs).
  So for each S2/S3 record the real question is "which single S1 is it, or none?"
- Matches per S1 entity: mostly 2 to 6, maximum 11, mean about 3.5. 5.6% of S1 entities have no match.
- About 25% of S2/S3 records match nothing (distractors).
- One S1 entity often matches several records from the same source (near-duplicates inside S2/S3).

5. NOISE PATTERNS (real examples from train)
Names:
- Indian scripts: "बेस्ट इंफोटेक लिमिटेड" is "Best Infotech Limited" (English words written in
  Devanagari; Telugu, Tamil and Kannada also appear).
- Website or handle forms: "orthopedicsafehealth.com", "@jexfirst", "Bestinfotech.Com",
  "bnpgroupcompaniesdelhi.com" (spaces and legal words removed).
- Invented trade names with the same address: "Dovacira", "Onyxonyx", "Dovalyrafaye" are true matches
  found only through the address.
- Rename notes: "Irisyn One formerly: Tirth Resources Private".
- Typos: swapped, doubled or dropped letters ("Pdivate", "Haeelth", "Mitllls"), digits for letters
  ("Ing0fche"), fully scrambled words ("Ttuaesb" for "Tubes").
- Words dropped from the end: "Jex First Focus" -> "Jex First", "Vanguard Data Collective" -> "Vanguard Data".
- Word order shuffled: "Techinfra Gangaya Limited", "of Group Bnp Companies-Delhi Limited".
- Legal words added, dropped or changed: Pvt/Private, Ltd/Limited, "[LLC]", "The ...".
- Fake accents on English words ("Córporation", "Fócus"); France also has real accents.
- Hyphens, brackets and spacing: "Private-Limited", "Gangaya (Techinfra)", double spaces.
- Professional suffixes on person-named businesses: "Loreen K. Blair, DO", "Gilly Brunell, DPM Inc."
Addresses:
- Parts reordered ("NORTH WEST DELHI, HOUSE NO.-591, Delhi, G.F, ..."), parts dropped ("177B, Jaipur, RJ"),
  or the whole address empty. Literal "null" and "<NULL>" inside addresses.
- Extra numbers inserted ("#7-67", "No 954", "DOOR NO 187", "PO Box 6565"); numbers with typos
  ("27/2" vs "28/2"); leading zeros ("053" vs "53"); "##51".
- Case: UPPERCASE in one source, mixed case in another.
- Abbreviations, including wrong expansions: "ST" -> "SAINT", Dr/Drive, Rd/Road.
- State as code or full name: IA/Iowa, TN/Tennessee, RJ/Rajasthan, DL/Delhi, GJ/Gujarat, MH/Maharashtra;
  Indian state names in Indian scripts ("राजस्थान").
- City typos and suffixes: "SOLN" for Solon, "Flagstaf FCDP".
- Indian formats: "H.No.-1504", "Plot No", "P No", "Flat No.-53", "Door No", "C/o", "G.F", "Near SBI ATM".

6. HARD RULES (breaking these can get us disqualified)
- No external data or lookups: no geocoding, business registries, web APIs, downloaded gazetteers or
  address lists. Small hand-written dictionaries in our code are fine (abbreviations, legal words, state
  codes, old/new city names like Bombay/Mumbai, French street words).
- Any ML model must be MIT or Apache 2.0 licensed and at most 8B parameters. Check the licence first.
- Libraries must be permissively licensed: use rapidfuzz, never fuzzywuzzy or python-Levenshtein;
  never unidecode (GPL).
- Never hard-code, filter or one-hot the country to {US, India}. Unknown countries use generic rules.
- Never commit data, outputs or models to git. The dataset stays in the team's private Google Drive.

7. PIPELINE, FILES AND OWNERS
Stages pass Parquet files in data/interim/ named {split}_{stage}.parquet; split is dev, train, test or
testsample. Every record gets an integer id: rid = source number * 10^10 + the number in its entity_id
("S2-133132809" -> 20133132809). Use rid everywhere; entity_id strings are only for writing outputs.
- load (src/ber/io_utils.py, Sidharth) -> records: rid, entity_id, src (1/2/3), country, name_raw, addr_raw
- normalize (src/ber/normalize.py, Shankhadeep) -> norm: records + name_norm, name_core, legal_form,
  addr_norm, postcode, addr_numbers, city, state, script (extra columns allowed)
- blocking (src/ber/blocking.py, Shubham) -> candidates: s1_rid, cand_rid, one 0/1 column p_<pass> per
  blocking pass, block_score. This table IS candidate_pairs.tsv; the model scores exactly these pairs.
- embeddings (src/ber/embeddings.py, Shankhadeep, from Saturday) -> vectors per rid + an extra blocking pass
- features (src/ber/features.py, Harshvardhan) -> features: s1_rid, cand_rid, numeric f_* columns
- model (src/ber/model.py, Harshvardhan) -> scores: s1_rid, cand_rid, prob (well calibrated)
- decide (src/ber/decide.py, Sidharth) -> the two output files. Final matches must be a subset of candidates.

Keep these function signatures stable: normalize_records(records), generate_candidates(norm),
compute_features(cands, norm), train(df), predict(booster, feats), decide.apply(scores, recipe).
Adding columns or keyword arguments with defaults is fine; renaming or removing is not.
Every stage already has a working simple version (v0) in the repo; each owner replaces theirs.

8. STRATEGY WE ARE FOLLOWING
- Blocking: search from the S2/S3 side into S1 (each S2/S3 record keeps its few best S1 candidates),
  plus a forward pass per S1; several independent passes (name characters, address, exact keys,
  embeddings) are combined. Target: keep at least 99.5% of true pairs with as few candidates as possible.
- Model: LightGBM on pair similarity features, then a second LightGBM with "context" features: how this
  pair compares with the other candidates of the same S1 and of the same S2/S3 record.
- Decision: one-to-one (each S2/S3 record goes to its best S1 at most), then for each S1 choose how many
  candidates to keep by maximising expected F0.5 (this also handles "no match" entities).
- France has no labels: every feature must mean the same thing in any country; French-specific
  knowledge goes only into normalization dictionaries.

9. COMMANDS (Windows, with the virtual environment active, from the repo folder)
  pip install -r requirements.txt
  pip install -e .
  python -m ber.normalize --split dev
  python -m ber.blocking --split dev
  python -m ber.features --split dev
  python -m ber.pipeline train --split dev --tag <name>
  python -m ber.pipeline predict --split test --tag <name>     (full data: Sidharth only)
  python -m pytest tests -q                                    (must pass before every pull request)

10. VALIDATION
- S1 entities are split into 5 folds by a hash of rid (ber.split.fold_of); fold 0 is validation and
  candidates follow their S1 entity.
- The dev pack (data/interim/dev_*.parquet) is 10% of train S1 entities with all their matches plus 10%
  of unmatched S2/S3 records. Look-alikes are therefore about 10x rarer than in the real data: dev
  precision and candidate counts are optimistic. Sidharth confirms important changes on full train.
- Report: overall F0.5, F0.5 per country, singleton F0.5, micro precision and recall; for blocking also
  pair_recall, entities_fully_covered, ceiling_f05 and candidates per S1 (mean, p95).

11. CODE RULES
- Python 3.11 or newer (lead machine uses 3.14), pandas + pyarrow, numpy, rapidfuzz, scikit-learn, LightGBM. On Windows, guard any
  multiprocessing with if __name__ == "__main__":.
- Scale: test has 12M records and tens of millions of candidate pairs. Vectorise; never loop over rows in
  plain Python unless chunked and parallel; use rapidfuzz.process.cpdist(..., workers=-1) for pairwise
  string scores; process in chunks; keep ids as int64; delete big frames you no longer need.
- Every function gets a docstring (the judges check comments). Fixed seeds (ber.config.SEED). Every
  stage runnable from the command line. Add a small test in tests/ for each non-trivial function.
- Git: work on a branch named feat/<area>-<short-name>, open small pull requests into main, and paste
  your dev numbers in the pull request description. Sidharth merges.
- Files Sidharth owns (io_utils.py, evaluate.py, split.py, decide.py, pipeline.py, requirements.txt):
  do not edit them. If you need a change there, describe it in your pull request. If you need a new
  package, write its name and version in the pull request description; Sidharth adds it.
- Time and memory budgets for the FULL test set on Sidharth's laptop (20 cores, 24 GB): normalize under
  15 minutes; blocking under 60 minutes and 20 GB; features under 45 minutes and 10 GB for about 50M
  pairs; prediction with all model stages and fold models under 20 minutes; the whole test run under
  2.5 hours. Every stage must print its own time and memory; the pipeline logs both per stage in
  experiments/results.jsonl. Measure on the dev pack and scale up (dev is about 10% of full size).

12. HOW TO WORK WITH ME
- When you change a file, give me the complete file, not fragments, unless I ask for a small patch.
- Give exact Windows commands. Before large code, list your plan in 8 bullets or fewer.
- After code, tell me the exact command to run and exactly which numbers to paste back to you.
- Never invent facts about the data. If you need to know something, give me a short script that prints it.
- Keep everything fast enough for 12M records, and keep the rules in section 6 in every suggestion.
```

## Team machines
- Sidharth: i7-14700HX, 24 GB RAM, RTX 5060 8 GB (the only machine that runs full train/test). Claude Code.
- Shankhadeep: 16 GB RAM, RTX 3050 4 GB. ChatGPT.
- Shubham: 16 GB RAM, RTX 3060 6 GB. ChatGPT and Claude. Away Saturday.
- Harshvardhan: 16 GB RAM, RTX 4050 6 GB. Codex. Busy Friday daytime.

## Status (Sidharth keeps this current)
- v0 of every stage is in main and passes a synthetic end-to-end test (`python -m pytest tests -q`).
- Confirmed: each S2/S3 record belongs to at most one S1 entity.
- Confirmed on full train (scripts/eda_checks.py): matched records always share the country label (0 of 7,638,365 true pairs cross countries), so blocking may stay within one country label.
- Before Saturday embeddings: confirm PyTorch+CUDA installs on Python 3.14 for the RTX 5060; if not, make a separate 3.12 env for embeddings only.
- v4 (Sun 27 Sep): normalize adds `name_phon` (ber.translit.phonetic: Indic-script transliteration + phonetic key,
  shared by English and Indian-script spellings). Blocking adds passes p_phon and p_name_tfidf and picks each
  record's rarest address words for anchors. features.py uses name_phon; the stage-0 pruner adds phon_ratio.
