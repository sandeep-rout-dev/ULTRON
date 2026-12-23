"""Write the frozen web test (gap 4), once, before any model has learned to read the web.

  python scripts/make_web_test.py          then score with: python scripts/evaluate_computer.py --test config/eval/web_test_v1.json

Its pages come from articles practice never uses, and its wordings are held out of practice (tests/test_browser.py).
It is never rewritten: change the generator and you need web_test_v2.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.training.instruction_tuning import tasks as T  # noqa: E402
from ultron.training.instruction_tuning import web_tasks  # noqa: E402

OUT = ROOT / "config" / "eval" / "web_test_v1.json"


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists and is frozen; it is never rewritten")
    examples = web_tasks.test_examples()
    T.save_test(OUT, examples)
    print(f"{len(examples)} requests -> {OUT}  sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
