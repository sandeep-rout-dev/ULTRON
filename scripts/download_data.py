"""Download registered datasets (resumable, checksummed, licence recorded).

  python scripts/download_data.py --list
  python scripts/download_data.py tinystories wikipedia fineweb_edu
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.training.datasets.registry import REGISTRY, download  # noqa: E402

DATA_ROOT = Path("C:/ULTRON_DATA/datasets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.names:
        for n, s in REGISTRY.items():
            tag = " [local]" if s.local else ""
            ai = " [LLM-generated]" if s.llm_generated else ""
            print(f"{n:<20} {s.license:<35}{tag}{ai}\n    {s.description}")
        return
    for n in args.names:
        if n not in REGISTRY:
            raise SystemExit(f"unknown dataset {n}; see --list")
        print(f"== {n} ({REGISTRY[n].license})")
        download(REGISTRY[n], DATA_ROOT)


if __name__ == "__main__":
    main()
