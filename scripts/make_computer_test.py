"""Write the frozen computer test (Phase 13), once, before any model has learned the new tools.

  python scripts/make_computer_test.py

Its wordings and names are held out of practice (tests/test_computer.py checks this).
It is never rewritten: change the generator and you need a new file, computer_test_v2.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.training.instruction_tuning import computer_tasks as C  # noqa: E402
from ultron.training.instruction_tuning import tasks as T  # noqa: E402

OUT = ROOT / "config" / "eval" / "computer_test_v1.json"


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists and is frozen; it is never rewritten")
    examples = C.test_examples()
    T.save_test(OUT, examples)
    print(f"{len(examples)} commands -> {OUT}  sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
