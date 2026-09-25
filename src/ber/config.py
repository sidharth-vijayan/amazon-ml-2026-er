"""Paths and constants shared by every stage.

Set the BER_DATA_DIR environment variable to move the data folder; by default it
is <repo>/data. Layout:
    data/raw/student_resource/   the unzipped starter kit (dataset/, utils/)
    data/interim/                Parquet files passed between stages
    data/models/                 trained models
    output/                      submission files
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BER_DATA_DIR", REPO / "data"))
RAW = DATA / "raw" / "student_resource" / "dataset"
VALIDATOR = DATA / "raw" / "student_resource" / "utils" / "validate_submission.py"
INTERIM = DATA / "interim"
MODELS = DATA / "models"
OUTPUT = Path(os.environ.get("BER_OUTPUT_DIR", REPO / "output"))
RESULTS = Path(os.environ.get("BER_RESULTS", REPO / "experiments" / "results.jsonl"))   # run log (tests redirect it)

SEED = 42
N_FOLDS = 5          # S1 entities are hashed into folds; fold 0 is validation
VAL_FOLD = 0
RID_BASE = 10**10    # rid = src * RID_BASE + numeric part of entity_id


def interim(split: str, stage: str) -> Path:
    """Path of a stage's Parquet file, e.g. interim('dev', 'norm') -> data/interim/dev_norm.parquet."""
    INTERIM.mkdir(parents=True, exist_ok=True)
    return INTERIM / f"{split}_{stage}.parquet"
