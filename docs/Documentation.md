# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** git happens
**Team Members:** Sidharth Vijayan, Shankhadeep Mandal, Harshvardhan Salunke, Shubham Singh
**Submission Date:** 27 September 2026

---

## 1. Executive Summary

We resolve each S2/S3 record to at most one S1 business with a four-stage pipeline: text normalisation that
includes our own transliteration of the nine Indian scripts into a script-independent phonetic key;
recall-first multi-pass blocking; a small learned pruner that cuts the candidate set to at most 10 pairs per S1
entity, after which the first matching model removes the hopeless pairs (about 4.2 candidates
per S1 remain); and a two-stage LightGBM matcher whose calibrated probabilities feed a per-entity
expected-F0.5 decision. The biggest single gain came from treating blocking as the main problem. Measured on
the full training density, blocking recall went from 0.62 (our first design) to 0.960, and
validation macro F0.5 reached 0.97706 (public leaderboard 0.966753).

---

## 2. Methodology

### 2.1 Problem Analysis

Facts we measured on the 12.5M training records, and how each shaped the design:

| Observation | Consequence for the design |
|---|---|
| Every S2/S3 record belongs to at most one S1 (0 exceptions in 7,638,365 true pairs) | One-to-one assignment in the decision step; blocking searches from the S2/S3 side ("which S1 is this, or none?") |
| Matched records always share the country label (0 exceptions) | All blocking runs per country, which bounds memory |
| 5.6% of S1 entities have no match; 3.5 matches per S1 on average | Singletons matter: a false match on one costs a full point for that entity |
| Distractors are generated near-copies of real S1 records: house number shifted by 1–10, one name word changed, a different business at the same address | Precision needs number-aware features, and comparing a pair with the other candidates of the same S1 and of the same S2/S3 |
| English names written in Indian scripts ("बेस्ट इंफोटेक लिमिटेड" = "Best Infotech Limited"): about 28% of India's blocking misses and about half of India's false matches in our first full run | We wrote a Unicode-block transliteration and phonetic key (section 3.1) |
| Website/handle forms ("maisonlamicalesas.com", "#murrayunited"), rename notes ("Wexjax formerly Horizon Mountain Securities LP"), empty addresses | Name keys ignore spacing, legal words and web fragments; the phonetic key uses the former name |
| Records of one business inside one source are copies of the same corrupted text: the same inserted house number ("#7-67"), the same typo in the address, the same name variant. Look-alike false matches carry different inserted numbers | Stage 2 compares each candidate with the S1's confident candidates, same-source and any-source (sibling evidence, section 4); empty-address twins of a strong candidate are added in blocking (section 3.3) |
| Test has more S2/S3 records per S1 than train (5.8 vs 4.7) and a country (France) that is absent from train | Validation precision is optimistic; every feature is country-neutral; French knowledge lives only in normalisation dictionaries |

The most expensive lesson was about **density**. Our first blocker was tuned on a 10% development pack. It kept
0.77 of true pairs there but only 0.62 on the full training set, because at real density each S1 has about
ten times more look-alike records competing for its candidate slots. From then on, every blocking change was
accepted only on a one-third-density "mid pack" or on full train.

### 2.2 Solution Strategy

**Approach Type:** Blocking + learned pruning + two-stage gradient-boosted classifier + expected-F0.5 decision.

**Core Innovation:** (1) A script-independent phonetic key for business names, built from a single table
indexed by the character's position inside the ISCII-derived Unicode blocks, shared by all nine Indic scripts,
so English and Indian-script spellings of the same name collide. (2) Recall-first blocking in which a trained
pruner, not a hand-tuned similarity cap, decides which candidates survive. It runs inside the blocking loop,
so each S1 can be offered up to 250 candidates without running out of memory. (3) Sibling evidence in the
second matching stage: a candidate is compared with the S1's other confident candidates, because records of
one business inside a source are copies of the same corrupted text.

Pipeline: `normalize → blocking (9 passes, per country) → stage-0 pruner → pair features → two-stage LightGBM
→ exact expected-F0.5 decision per S1`.

---

## 3. Candidate Generation (Blocking)

### 3.1 Normalisation used by blocking

- Lower-casing, accent stripping (NFKD), punctuation to spaces, `&` → "and", canonical legal forms
  (pvt/private, ltd/limited, llc, inc, sarl, sas, eurl, …), street abbreviations for English and French
  (st/street, rd/road, ave/avenue, r/rue, imp/impasse, ch/chemin, …), address numbers with leading zeros
  stripped, and "null"/"<NULL>" removed.
- **Phonetic key (`name_phon`).**
  - Indic characters are transliterated by their offset inside the block, with inherent vowels, virama,
    nukta, anusvara and word-final schwa deletion handled for the scripts that do not write a final virama.
  - Both the transliterated and the Latin text then go through the same spelling simplifications (ph→f, x→ks,
    soft c/g, aspirates dropped, v/w/b merged) and are reduced to a consonant skeleton.
  - Stop words, legal forms and website fragments are removed.
  - Example: "Best Infotech Limited" and "बेस्ट इंफोटेक लिमिटेड" both become `bst anftk`. For rename notes, the
    key is built from the former name.

### 3.2 Passes

All passes run within one country label and are combined by union.

| Pass | Key / search | Catches |
|---|---|---|
| `p_core` | identical name core after sorting words | word-order shuffles |
| `p_tok` | one of the S1 name's two rarest words | dropped or extra words |
| `p_addr` | identical set of address numbers (≥4 digits) | trade names at the same address |
| `p_compact` | name core with spaces removed | website forms |
| `p_phon` | identical sorted phonetic key | Indian-script names, spelling variants |
| `p_addr_word` | address number + one of the record's 4 rarest address words | reordered or partial addresses |
| `p_addr_words` | pair of the record's rarest address words | missing or changed numbers, invented names |
| `p_addr_tfidf` | character 3-gram TF-IDF of the address; each S2/S3 keeps its top 5 S1 | typos in addresses |
| `p_name_tfidf` | character 3-gram TF-IDF of the phonetic key without spaces; top 5 per S2/S3 | typos, glued names, empty addresses |

Key design choices:
- **Frequency caps.** Keys shared by more than 200 S2/S3 records are ignored; they would add many useless pairs.
- **Rarest words, not longest.** Address anchors use each record's *rarest* words, measured by document
  frequency within the country. Using the longest words let region names ("Nouvelle-Aquitaine",
  "Maharashtra") crowd out street names.
- **Pruned TF-IDF.** Character patterns found in more than 1% of S1 addresses or names are ignored. This cut the
  sparse top-k search (sparse_dot_topn) on the mid pack from about 30 minutes to about 100 seconds for one
  country, while the union recall of all passes stayed about the same.

### 3.3 Ranking, cap and learned pruning

- **Cheap score.** Each pair in the union gets
  `0.6 × max(token_set(name), ratio(phonetic)) + 0.4 × token_set(address)`. Pairs whose names are in
  different scripts are ranked by address similarity (or the phonetic mix when better).
- **Cap.** Each S1 keeps its top 250 pairs by this score (100 in v5).
- **Stage-0 pruner.** A 15-leaf LightGBM on cheap signals scores those pairs inside the blocking loop. The
  signals are the pass flags, block score, name ratio, token-set and partial ratios, phonetic ratio, and
  address-number overlap (Jaccard, nesting, shared count).
- **Selection.** The pruner keeps each S1's best 25 pairs inside the loop; a pair then survives if it is among
  its S1's top 10 **and** its S2/S3 record's top 3.
- **Final filter.** The stage-1 matching models (section 4) score the survivors and pairs below probability
  0.01 are dropped before stage 2. On validation this cut 7.9 → 3.8 candidates per S1 with identical F0.5
  (pair recall 0.9542 → 0.9538): the decision step never selects such pairs. `candidate_pairs.tsv` lists
  exactly the pairs that stage 2 scored.
- **Two-hop exact-name twins.** After selection, an S2/S3 record with an empty address is added to an S1 when
  its normalised name exactly equals that of a same-source record among the S1's five best candidates
  (`blocking.two_hop_names`; name groups of 2–20 records only). These twins are the within-source copies
  described in section 2.1, and without an address the cheap score ranked them below look-alikes.

Our error analysis showed about 98% of the remaining v4 misses were cut by the old cheap-score cap of 25, not
missed by the passes. Letting the pruner rank long lists was the single largest recall gain.

**Blocking evolution (validation fold):**

| Version | Density | Pair recall | Candidates / S1 |
|---|---|---|---|
| v0 (exact keys, top-50 per S1) | full train | 0.618 | 20.9 |
| v3 (anchors + pruned address TF-IDF + pruner) | full train | 0.918 | 7.2 |
| v4 (+ phonetic key, name TF-IDF, rarest-word anchors) | mid pack (1/3) | 0.951 | 7.5 |
| v5 (+ cap 100 ranked by the in-loop pruner) | mid pack (1/3) | 0.968 | 7.4 |
| v5 | full train | 0.954 | 7.9 |
| v6 (cap 250, pruner keeps 25 per S1) | full train | 0.959 | 7.5 |
| v6 + two-hop name twins (final) | full train | 0.960 | 7.6 |
| v5 + stage-1 filter (p ≥ 0.01), measured on full_v5 | full train | 0.954 | 3.8 |

- **Candidate pairs generated (test):** 7,291,499, i.e. 4.21 per S1 entity (14.19M before the stage-1
  filter), against
  the 1.73M × 9.97M = 1.7 × 10¹³ possible pairs.
- **How we ensured true matches were not lost:**
  - Several independent passes each target a different noise type.
  - Recall was measured per pass ("found only by this pass") and per failure category on full-density data.
  - Pruning was accepted only when it lost less than 0.5% of true pairs.

---

## 4. Matching Model

**Features used** (computed with rapidfuzz `cpdist`, chunked):
- **Name:** ratio, token-set, token-sort, partial ratio, Jaro-Winkler and Levenshtein on the normalised name,
  the name core, the compact name and the phonetic key; IDF-weighted word overlap; length ratio; word-count
  difference; "names equal except the first token"; "one word differs by 1–2 edits"; legal-form agreement;
  website form; script difference.
- **Address:** token-set, token-sort and partial ratio on the normalised address; address-number sets (equal,
  nested, Jaccard); empty-address flags; how many S2/S3 records share the address.
- **Blocking context:** which passes proposed the pair, block score, its rank within the S1's candidates,
  number of candidates, gap to the best candidate, S1 name popularity.
- **Stage-2 context features:** the pair's stage-1 probability compared with the best and second-best
  candidate of the same S1 and of the same S2/S3 record, and the strongest similarity to a sibling candidate.
  Near-duplicate S2/S3 records of one business support each other.
- **Sibling evidence:** for each pair, its best name and address token-set similarity and exact address-number
  agreement with any confident candidate (stage-1 p ≥ 0.5) of the same S1, separately for candidates from the
  same source and from any source, plus how many such candidates there are (`model.sibling_evidence`).

**Model type:**
- **Stage 1:** four LightGBM models (127 leaves, learning rate 0.08, early stopping), each trained with one
  of folds 1–4 held out, giving out-of-fold probabilities. They were trained on the v5 candidate set; the
  final v6 candidates have the same shape (at most 10 per S1 and 3 per record), so no refit was needed.
- **Stage 2:** a LightGBM on the pair features, the stage-1 probabilities and the context features, including
  sibling evidence, refit on the v6 candidate pairs. On the same validation pairs the refit scored 0.97706
  against 0.97584 for the earlier stage 2; averaging the two models was worse at every weight we tried.
- **Calibration:** isotonic, fitted on the validation fold with cross-fitting.
- **Folds:** assigned by a hash of the S1 id, so all candidates of an entity share a fold. Fold 0 is never
  used for training.

**Threshold selection method:** there is no global threshold.
- For each S1, we choose how many of its top candidates to predict (0 to 16) by maximising expected F0.5
  under the calibrated probabilities, treating the candidates as independent Bernoulli outcomes. Predicting
  nothing is one of the options, which is how singletons are handled.
- The expectation is computed exactly (`decide.expected_f05_exact`). The number of true matches among the
  chosen top k and among the remaining candidates both follow Poisson-binomial distributions, built with
  prefix and suffix convolutions, and F0.5 = 1.25·TP / (k + 0.25·G) is averaged over both. Our first version
  sampled 256 outcomes and scored 0.97437 or 0.97439 depending on the seed. The exact version scored 0.97440
  and runs six times faster (5 s for the validation fold).
- On validation this beat every fixed threshold we tried (0.97440 against 0.97389 for the best one, 0.6; see
  appendix B.1).
  Adding a one-to-one step first (each S2/S3 record keeps only its most probable S1) scored the same, because
  the context features already carry that competition.
- The final submission uses one-to-one followed by exact expected F0.5 (`o2o+efx`), which tied with
  `efx` alone on validation (0.97706) and guarantees that no S2/S3 record is given to two S1 entities.

---

## 5. Results & Error Analysis

- **F0.5 score (macro, validation fold 0 of full train):** 0.97706 (India 0.9695, US 0.9821);
  micro precision 0.9965, micro recall 0.9438.
- **Public leaderboard history:** 0.759 (v0) → 0.771 (v1) → 0.941 (v3 blocking + two-stage model) →
  0.9611 (v5) → 0.9636 (v6 blocking, exact decision) → **0.966753** (final: two-hop twins and the stage-2
  refit with sibling evidence).

Where the remaining loss comes from, before v4 (counterfactuals on a 25% sample of the validation fold):
recovering all blocking misses would add +0.029, removing all false positives +0.009, and recovering the
matcher's misses +0.008. That is why the last two iterations went into blocking.

The same breakdown for full_v5 (v5 blocking, whole validation fold):
- **Blocking** cost 0.0155 (India 0.0239, US 0.0099): 70,070 true pairs never became candidates.
- **Matching** cost 0.0103: 0.0056 from rejected true matches, 0.0031 from extra false matches and 0.0017 from
  false matches on S1 entities that have no true match.
- Of the 26,622 true pairs the model saw but rejected, 37% had an empty address on one side, against 2% of the
  accepted true pairs. Their median probability was 0.42, so these are name-only decisions on common names.
- The 6,637 false matches had a median probability of 0.90. The remaining precision errors are confident ones,
  mostly generated near-copies that differ only in the house number.

- **Common false positives (wrong merges):**
  - Generated near-copies: the same street with the house number shifted by a few units ("142" vs "143
    Avenue du Truc"), often with one name word swapped.
  - The same generic name in a different city ("Centre Hospitalier Bernard", Roubaix vs Tourcoing).
  - In India, cross-script pairs where the transliterated name differs slightly and the address is a busy
    commercial complex.
- **Common false negatives (missed matches):**
  - An empty address on one side together with a heavily abbreviated name.
  - Invented trade names whose only link is a partial address.
  - Indian-script names whose transliteration diverges from the English spelling (Tamil voicing, Bengali/Odia
    "bh" for "v").

---

## 6. Conclusion

Entity resolution at this scale is decided in candidate generation. Our matcher kept about 98% of the true
pairs it was shown at 99.5% precision from early on, and almost every later gain came from getting more true
pairs in front of it without growing the candidate set. We did that with script-independent name keys,
rarity-aware address anchors and a learned pruner. The main lesson was methodological: measure blocking at the
real data density before trusting any number.

---

## Appendix

### A. Code Artefacts

`code/business_entity_resolution/`:
- `src/ber/io_utils.py`: loading, integer record ids, submission writing
- `src/ber/normalize.py`, `src/ber/translit.py`: normalisation and the Indic transliteration / phonetic key
- `src/ber/blocking.py`, `src/ber/pruner.py`: candidate generation and the stage-0 pruner
- `src/ber/features.py`, `src/ber/model.py`: pair features and the two-stage LightGBM
- `src/ber/decide.py`, `src/ber/evaluate.py`: decisions and the exact challenge metric
- `src/ber/split.py`: folds and development packs
- `src/ber/pipeline.py`: the runner, which caches each stage and logs time and memory per stage
- `scripts/run_final.sh`: one command from raw data to both submitted files (see README.md)
- `tests/`: unit tests, including a synthetic end-to-end run

### B. Additional Results

**B.1 Decision rules** (runA model, validation fold 0, 442k S1 entities):

| Decision | F0.5 | Micro precision | Micro recall | Singletons |
|---|---|---|---|---|
| threshold 0.3 | 0.96803 | 0.9826 | 0.9489 | 0.9562 |
| threshold 0.5 | 0.97349 | 0.9921 | 0.9428 | 0.9746 |
| threshold 0.6 | 0.97389 | 0.9933 | 0.9414 | 0.9782 |
| one-to-one + threshold 0.6 | 0.97389 | 0.9933 | 0.9414 | 0.9782 |
| expected F0.5, 256 samples | 0.97437 | 0.9955 | 0.9367 | 0.9724 |
| one-to-one + expected F0.5, 256 samples | 0.97436 | 0.9955 | 0.9367 | 0.9726 |
| expected F0.5, exact | 0.97440 | 0.9955 | 0.9367 | - |

**B.2 Stage-1 probability as the last candidate filter** (full_v5 model, validation fold 0):

| Keep pairs with stage-1 p ≥ | Candidates / S1 | Pair recall | F0.5 |
|---|---|---|---|
| 0 (all) | 7.90 | 0.9542 | 0.97424 |
| 0.001 | 4.52 | 0.9541 | 0.97427 |
| 0.01 (used) | 3.82 | 0.9538 | 0.97424 |
| 0.03 | 3.61 | 0.9531 | 0.97427 |

**B.3 Averaging two models' logits** (runA and full_v5, same candidate pairs, exact expected F0.5):

| Weight of runA | 0 | 0.3 | 0.5 | 0.6 | 0.7 | 1 |
|---|---|---|---|---|---|---|
| F0.5 | 0.97425 | 0.97439 | 0.97447 | 0.97448 | 0.97446 | 0.97440 |

**B.4 Where the leaderboard gap comes from.** Validation reweighted to the test country mix gave 0.972, the
leaderboard 0.9611. We submitted the same run with every French S1 left empty (score 0.830). With 15.0% French
S1 entities, of which about 5.5% are true singletons, this puts France at about 0.93 and India + US at about
0.966. A second probe changed only the French normalisation (French legal words, "bis"/"ter" house numbers)
and scored 0.960, so it was reverted. Removing 19% of the validation S1 entities, so that their true records
stay behind as unmatched look-alikes (test has more S2/S3 records per S1 than train), cost only 0.0014, so
records without an S1 explain little of the gap.
