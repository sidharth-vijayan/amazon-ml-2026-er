"""Build the final submission zip required by the challenge, then re-validate the packaged outputs.

Layout produced (see the starter kit README, "Final Submission Package"):
    <team>_submission.zip
    ├── output/matching_results.tsv, output/candidate_pairs.tsv      (from output/test_<tag>/)
    ├── code/business_entity_resolution/src/ber/...                  (the pipeline package)
    ├── code/business_entity_resolution/{scripts,tests}/...          (run script, analysis scripts, tests)
    ├── code/business_entity_resolution/{README.md, requirements.txt, pyproject.toml}
    └── Documentation_template.md                                     (the filled methodology write-up)
Only source, docs and outputs are copied: no data, models, logs, git history or team-internal notes.
Run: python scripts/make_package.py --tag final --team git_happens --doc docs/Documentation.md
"""
import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE_FILES = ["README.md", "requirements.txt", "pyproject.toml"]
CODE_DIRS = ["src/ber", "scripts", "tests"]
SKIP = {"__pycache__", ".pytest_cache"}


def copy_tree(src: Path, dst: Path) -> None:
    """Copy a directory, skipping caches and compiled files."""
    for p in src.rglob("*"):
        if any(part in SKIP for part in p.parts) or p.suffix in {".pyc", ".pyo"}:
            continue
        target = dst / p.relative_to(src)
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="outputs are taken from output/test_<tag>/")
    ap.add_argument("--team", default="git_happens")
    ap.add_argument("--doc", default="docs/Documentation.md", help="the filled methodology document")
    a = ap.parse_args()

    out_src = REPO / "output" / f"test_{a.tag}"
    build = REPO / "build" / f"{a.team}_submission"
    if build.exists():
        shutil.rmtree(build)
    (build / "output").mkdir(parents=True)
    for f in ("matching_results.tsv", "candidate_pairs.tsv"):
        shutil.copy2(out_src / f, build / "output" / f)
    code = build / "code" / "business_entity_resolution"
    for d in CODE_DIRS:
        copy_tree(REPO / d, code / d)
    for f in CODE_FILES:
        shutil.copy2(REPO / f, code / f)
    shutil.copy2(REPO / a.doc, build / "Documentation_template.md")

    validator = REPO / "data" / "raw" / "student_resource" / "utils" / "validate_submission.py"
    res = subprocess.run([sys.executable, str(validator), "--matching", str(build / "output" / "matching_results.tsv"),
                          "--candidate", str(build / "output" / "candidate_pairs.tsv"),
                          "--test-dir", str(REPO / "data" / "raw" / "student_resource" / "dataset" / "test"), "--check-ids"])
    if res.returncode != 0:
        sys.exit("validator FAILED on the packaged outputs; zip not written")

    zpath = REPO / "build" / f"{a.team}_submission.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(build.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(build))   # contents at the zip root, as in the required layout
    print(f"wrote {zpath} ({zpath.stat().st_size / 1e6:.0f} MB)")
