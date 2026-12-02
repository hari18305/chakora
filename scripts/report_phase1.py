"""Write results/phase1.md from a dataset directory.

    python scripts/report_phase1.py --dataset data/v1

Run scripts/label_qa.py on the dataset first to include the label QA section.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chakora.dataset.splits import load_batches
from chakora.eval.phase1_report import build_report

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=REPO_ROOT / "configs" / "splits.yaml")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "phase1.md")
    args = ap.parse_args()

    text = build_report(args.dataset, load_batches(args.splits), dataset_name=args.dataset.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
