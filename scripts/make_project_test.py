"""Write the frozen project test (gap 6), once, before any model has learned the new project tools.

  python scripts/make_project_test.py          then score with: python scripts/evaluate_computer.py --test config/eval/project_test_v1.json

Its names, slips and wordings are held out of practice (tests/test_computer.py).
It is never rewritten: change the generator and you need project_test_v2.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.training.instruction_tuning import tasks as T  # noqa: E402
from ultron.training.instruction_tuning import project_tasks  # noqa: E402

OUT = ROOT / "config" / "eval" / "project_test_v1.json"


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists and is frozen; it is never rewritten")
    examples = project_tasks.test_examples()
    T.save_test(OUT, examples)
    print(f"{len(examples)} requests -> {OUT}  sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
