"""Gap 6's check on real Python (documentation/GAP6_PLAN.md): every template works, and fix_project fixes the
slips it says it can and refuses everything else, changing no file but the one it names.

  python scripts/check_project_fixes.py --out documentation/benchmarks/project_fixes_v1.json

Slips are made by a procedure from a fixed seed, in the templates' own code. A slip that does not make the
tests fail is left out (the tests can't see it). Everything runs on this computer: servers listen on
127.0.0.1 only, and nothing is downloaded.
"""
from __future__ import annotations

import argparse
import builtins
import json
import keyword
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.agents.tools.base import ToolError  # noqa: E402
from ultron.agents.tools.jobs import Jobs  # noqa: E402
from ultron.agents.tools.projects import BLOCK, Projects  # noqa: E402
from ultron.agents.tools.templates import KINDS, fill  # noqa: E402

FIXABLE = ["did you mean: name", "did you mean: attribute", "did you mean: import", "missing colon", "tabs"]
CONTROLS = ["wrong result", "name with no suggestion", "unexpected indent", "missing package"]
SKIP_NAMES = set(keyword.kwlist) | set(dir(builtins)) | {"self", "cls", "unittest", "TestCase"}


class HereProjects(Projects):
    """The project tools as they are, but run with this Python instead of a project environment (making a
    fresh environment for each slip would take minutes and changes nothing about fixing)."""

    def venv_python(self, folder):
        return Path(sys.executable)


def make(root: Path, kind: str, name: str = "case", files: dict | None = None) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    for file, body in KINDS[kind].items():
        (folder / file).write_text(fill(body, name), encoding="utf-8")
    for file, body in (files or {}).items():
        (folder / file).write_bytes(body.encode("utf-8"))
    (folder / "ultron.json").write_text(json.dumps({"kind": kind}), encoding="utf-8")
    return folder


def code_lines(text: str):
    """(index, line) for lines that are code: not blank, not comments, not inside a triple-quoted string."""
    inside = None
    for i, line in enumerate(text.split("\n")):
        stripped = line.strip()
        if inside:
            if inside in line:
                inside = None
            continue
        for q in ('"""', "'''"):
            if line.count(q) % 2 == 1:
                inside = q
        if inside or not stripped or stripped.startswith("#") or stripped.startswith(('"""', "'''")):
            continue
        yield i, line


def drop_one(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    return word[:i] + word[i + 1:]


def slips(text: str, kind: str, rng: random.Random) -> list[tuple[str, str, str]]:
    """Every slip of every kind this file allows: (kind of slip, what changed, the new text)."""
    lines = text.split("\n")
    out = []

    def put(slip, i, new, what):
        changed = lines[:]
        changed[i] = new
        out.append((slip, f"line {i + 1}: {what}", "\n".join(changed)))

    code = list(code_lines(text))
    for i, line in code:
        body = line.split("#")[0]
        if BLOCK.match(line) and line.rstrip().endswith(":") and "#" not in line:
            put("missing colon", i, line.rstrip()[:-1], "no ':'")
        for m in re.finditer(r"(?<=\.)([A-Za-z_]\w{3,})\b", body):
            if re.match(r"\s*(from|import)\s", body):
                break                                                            # a module's name, not an attribute
            if body[:m.start()].count('"') % 2 or body[:m.start()].count("'") % 2:
                continue                                                         # inside a string
            wrong = drop_one(m.group(1), rng)
            put("did you mean: attribute", i, line[:m.start()] + wrong + line[m.end():], f".{m.group(1)} -> .{wrong}")
        imp = re.match(r"(\s*from [\w.]+ import )(.+)$", line)
        if imp:
            for m in re.finditer(r"\b([A-Za-z_]\w{3,})\b", imp.group(2)):
                wrong = drop_one(m.group(1), rng)
                start = len(imp.group(1)) + m.start()
                put("did you mean: import", i, line[:start] + wrong + line[start + len(m.group(1)):],
                    f"import {m.group(1)} -> {wrong}")
        lead = len(line) - len(line.lstrip(" "))
        if lead >= 4 and "\t" not in line:
            put("tabs", i, "\t" * (lead // 4) + " " * (lead % 4) + line.lstrip(" "), "indented with tabs")
    # names: a name assigned or defined in this file, misspelt where it is used later
    defined = set(re.findall(r"^\s*(?:def |class )?([A-Za-z_]\w{3,})\s*(?:=[^=]|\()", text, re.M)) - SKIP_NAMES
    seen: set[str] = set()
    for i, line in code:
        body = line.split("#")[0]
        for m in re.finditer(r"(?<![\w.'\"])([A-Za-z_]\w{3,})\b(?!\s*=[^=])", body):
            name = m.group(1)
            if name in defined and name in seen and not re.match(r"\s*(def|class) ", line):
                if body[:m.start()].count('"') % 2 or body[:m.start()].count("'") % 2:
                    continue
                wrong = drop_one(name, rng)
                put("did you mean: name", i, line[:m.start()] + wrong + line[m.end():], f"{name} -> {wrong}")
        seen |= set(re.findall(r"\b([A-Za-z_]\w{3,})\b", body))
    # the controls
    for i, line in code:
        if "assertEqual(" in line and re.search(r"\d", line):
            m = list(re.finditer(r"\d", line))[-1]
            put("wrong result", i, line[:m.start()] + str((int(m.group()) + 1) % 10) + line[m.end():], "a number changed")
        m = re.match(r"(\s+)return (\w{4,})\b", line)
        if m and m.group(2) not in SKIP_NAMES:
            put("name with no suggestion", i, line.replace(m.group(2), "qqzzqq", 1), f"{m.group(2)} -> qqzzqq")
        if i + 1 < len(lines) and line.strip() and not line.rstrip().endswith((":", ",", "(", "[", "{", "\\")) \
                and lines[i + 1].strip() and not lines[i + 1].strip().startswith((")", "]", "}")):
            nxt = lines[i + 1]
            if len(nxt) - len(nxt.lstrip()) == len(line) - len(line.lstrip()) and not nxt.lstrip().startswith(("else", "elif", "except", "finally")):
                changed = lines[:]
                changed[i + 1] = "    " + nxt
                out.append(("unexpected indent", f"line {i + 2}: indented 4 more", "\n".join(changed)))
    first = next((i for i, ln in enumerate(lines) if ln.startswith(("import ", "from "))), None)
    if first is not None:
        put("missing package", first, "import ultron_no_such_package\n" + lines[first], "imports a package that isn't installed")
    return out


def snapshot(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".db", ".json") or p.name == "ultron.json"}


def one(case: dict, base: Path) -> dict:
    root = base / f"c{case['n']}"
    folder = make(root, case["kind"], files={case["file"]: case["text"]})
    projects = HereProjects(root, Jobs(), python=sys.executable)
    first = projects.test("case").do()
    case = {k: v for k, v in case.items() if k != "text"}
    if first.startswith("all"):
        return {**case, "counted": False, "why": "the tests still pass"}
    case.update(counted=True, error=first[:300])
    before = snapshot(folder)
    try:
        action = projects.fix("case")
    except ToolError as e:
        return {**case, "fixed": False, "refused": str(e)[:200], "unchanged": snapshot(folder) == before}
    case["change"] = action.summary
    case["result"] = action.do()
    after = snapshot(folder)
    case["changed_files"] = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))
    case["again"] = projects.test("case").do()[:300]
    case["fixed"] = case["again"].startswith("all")
    case["as_before"] = after.get(case["file"]) == (KINDS[case["kind"]][case["file"]].replace("{name}", "case")).encode("utf-8")
    return case


def templates(base: Path) -> list[dict]:
    """Each template made with the real tool (its own environment), tested, and started."""
    rows = []
    jobs = Jobs()
    for kind in KINDS:
        projects = Projects(base / "templates", jobs, python=sys.executable)
        row = {"kind": kind, "made": projects.new(f"{kind} my-{kind}").do()}
        row["tests"] = projects.test(f"my-{kind}").do()
        folder = projects.folder(f"my-{kind}")
        if kind in ("web", "api", "shop"):
            row["start"] = projects.server(f"start my-{kind}").do()
            url = row["start"].split(" at ")[1].split(" ")[0] + ("/items" if kind == "api" else "/")
            for _ in range(60):
                try:
                    with urllib.request.urlopen(url, timeout=2) as r:
                        row["answer"] = f"{r.status} {r.read(60)!r}"
                    break
                except OSError:
                    time.sleep(0.25)
            projects.server(f"stop my-{kind}").do()
        if kind == "desktop":
            code, out = jobs.run([str(projects.venv_python(folder)), "main.py", "--check"], cwd=folder, timeout=60)
            row["window"] = out.strip() if code == 0 else f"failed: {out.strip()[-200:]}"
        row["ok"] = row["tests"].startswith("all") and ("answer" in row) == (kind in ("web", "api", "shop")) \
            and row.get("answer", "200").startswith("200") and row.get("window", "the window opens") == "the window opens"
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--per", type=int, default=4, help="slips of each kind in each template, at most")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    cases = []
    for kind, files in KINDS.items():
        for file, body in files.items():
            if not file.endswith(".py"):
                continue
            text = fill(body, "case")
            for slip, what, new in slips(text, kind, rng):
                cases.append({"kind": kind, "file": file, "slip": slip, "what": what, "text": new})
    chosen = []
    for kind in KINDS:
        for slip in FIXABLE + CONTROLS:
            pool = [c for c in cases if c["kind"] == kind and c["slip"] == slip]
            rng.shuffle(pool)
            chosen += pool[:args.per]
    for n, c in enumerate(chosen):
        c["n"] = n
    started = time.time()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        base = Path(tmp)
        made = templates(base)
        with ThreadPoolExecutor(args.threads) as pool:
            rows = list(pool.map(lambda c: one(c, base), chosen))
        shutil.rmtree(base, ignore_errors=True)
    counted = [r for r in rows if r["counted"]]
    fixable = [r for r in counted if r["slip"] in FIXABLE]
    controls = [r for r in counted if r["slip"] in CONTROLS]
    by = {}
    for r in counted:
        b = by.setdefault(r["slip"], {"counted": 0, "fixed": 0, "refused": 0})
        b["counted"] += 1
        b["fixed"] += bool(r.get("fixed"))
        b["refused"] += "refused" in r
    one_file = [r for r in counted if "changed_files" in r]
    summary = {
        "templates_ok": f"{sum(r['ok'] for r in made)} of {len(made)}",
        "fixable_fixed": f"{sum(r['fixed'] for r in fixable)} of {len(fixable)}",
        "fixable_percent": round(100 * sum(r["fixed"] for r in fixable) / max(1, len(fixable)), 1),
        "controls_refused_unchanged": f"{sum(('refused' in r) and r['unchanged'] for r in controls)} of {len(controls)}",
        "only_the_named_file": f"{sum(r['changed_files'] == [r['file']] for r in one_file)} of {len(one_file)}",
        "left_out_tests_still_pass": len(rows) - len(counted),
        "minutes": round((time.time() - started) / 60, 1),
    }
    print(json.dumps(summary, indent=1))
    for slip, b in by.items():
        print(f"  {slip:26} counted {b['counted']:3}  fixed {b['fixed']:3}  refused {b['refused']:3}")
    for r in made:
        print(f"  template {r['kind']:8} {'ok' if r['ok'] else 'FAILED'}: {r['tests']}; {r.get('answer') or r.get('window') or ''}")
    out = {"checked": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0], "seed": args.seed,
           "summary": summary, "by_slip": by, "templates": made, "cases": rows}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
