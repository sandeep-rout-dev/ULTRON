"""Dataset registry, downloader and document readers.

Every source ULTRON trains on is declared here with its licence. Nothing is
downloaded implicitly: `download()` is only called by scripts/download_data.py,
which the user runs (or approves) explicitly. Each download records its
size and SHA-256 in a manifest next to the file.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

HF = "https://huggingface.co/datasets"


@dataclass(frozen=True)
class DatasetSource:
    name: str
    license: str
    kind: str                       # "txt" | "parquet" | "jsonl"
    files: tuple[str, ...]          # URLs (remote) or absolute paths (local)
    description: str = ""
    separator: str | None = None    # for txt: string between documents
    text_field: str = "text"        # for parquet / jsonl
    llm_generated: bool = False     # written by another AI model (see decision D2)
    local: bool = False
    keep_field: str | None = None   # only rows whose keep_field is one of keep_values are read
    keep_values: tuple[str, ...] = ()


REGISTRY: dict[str, DatasetSource] = {
    "tinystories": DatasetSource(
        name="tinystories", license="CDLA-Sharing-1.0", kind="txt",
        files=(f"{HF}/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
               f"{HF}/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"),
        separator="<|endoftext|>", llm_generated=True,
        description="Short children's stories in simple English, written by GPT-4 (approved by user 2026-12-06)."),
    "wikipedia": DatasetSource(
        name="wikipedia", license="CC BY-SA 3.0 / GFDL", kind="parquet",
        files=tuple(f"{HF}/wikimedia/wikipedia/resolve/main/20231101.en/train-{i:05d}-of-00041.parquet"
                    for i in range(41)),       # 0: micro, 1-2: small_v1, 3-14: medium_v1 (user's yes 2026-12-24),
                                               # 15-28: medium_v1's second 10B, 29-40: its top-up toward 20B
                                               # (the user's 20B choice and "use the space", 2026-12-25)
        description="English Wikipedia, 2023-11-01 dump, all 41 shards (about 5.5B tokens)."),
    "simplewiki": DatasetSource(
        name="simplewiki", license="CC BY-SA 4.0", kind="jsonl",
        files=("C:/ULTRON_DATA/datasets/simplewiki/simplewiki-20261201.jsonl",), local=True,
        description="Simple English Wikipedia (2026-12-01 dump), whole articles as plain text "
                    "(scripts/export_simplewiki.py). Simple language and many facts; for ULTRON-small."),
    "fineweb_edu": DatasetSource(
        name="fineweb_edu", license="ODC-BY", kind="parquet",
        files=tuple(f"{HF}/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/{i:03d}_00000.parquet"
                    for i in range(14)),       # 0: micro, 1: small_v1, 2-6: medium_v1 (user's yes 2026-12-24),
                                               # 7-13: medium_v1's second 10B (user's yes 2026-12-25)
        description="Educational web pages filtered for quality, 10BT sample, all 14 shards (~12B tokens)."),
    "codeparrot": DatasetSource(
        name="codeparrot", license="each file's own licence; only MIT, Apache-2.0, BSD, ISC, Unlicense and CC0 are read",
        kind="jsonl", text_field="content", keep_field="license",
        keep_values=("mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "cc0-1.0"),
        files=tuple(f"{HF}/transformersbook/codeparrot/resolve/main/file-{i:012d}.json.gz" for i in range(12)),
        # 0-5: medium_v1 (user's yes 2026-12-24), 6-11: medium_v1's second 10B (user's yes 2026-12-25)
        description="Python files from GitHub with each repository's licence (CodeParrot); medium_v1, user's yes 2026-12-24."),
    "open_web_math": DatasetSource(
        name="open_web_math", license="ODC-BY", kind="parquet",
        files=tuple(f"{HF}/open-web-math/open-web-math/resolve/main/data/train-{name}.parquet" for name in (
            "00000-of-00114-5a023365406cb9c4", "00001-of-00114-e32fc2813a15f61c",
            "00002-of-00114-1429d96b99aec578", "00003-of-00114-e7fc257ef044bc03",
            # 4-8: medium_v1's second 10B (user's yes 2026-12-25)
            "00004-of-00114-3158c787ea8296d3", "00005-of-00114-c525c7efee442287",
            "00006-of-00114-c82ec070af45d226", "00007-of-00114-36c74b525c9694d4",
            "00008-of-00114-bf41cf8843148a70")),
        description="Web pages with mathematics, formulas kept (OpenWebMath); medium_v1, user's yes 2026-12-24."),
    # Chat data for instruction tuning (read by training/instruction_tuning/sources.py)
    "dolly": DatasetSource(
        name="dolly", license="CC BY-SA 3.0", kind="jsonl", text_field="response",
        files=(f"{HF}/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",),
        description="15k instructions and answers written by Databricks employees (approved by user 2026-12-08)."),
    "oasst1": DatasetSource(
        name="oasst1", license="Apache-2.0", kind="parquet",
        files=(f"{HF}/OpenAssistant/oasst1/resolve/main/data/train-00000-of-00001-b42a775f407cee45.parquet",
               f"{HF}/OpenAssistant/oasst1/resolve/main/data/validation-00000-of-00001-134b8fd0c89408b6.parquet"),
        description="Human-written multi-turn conversations with quality rankings (approved by user 2026-12-08)."),
    # Local development sources (already on this machine; used to test the pipeline)
    "local_dev": DatasetSource(
        name="local_dev", license="Europarl (no known restrictions) + PSF", kind="jsonl",
        files=("C:/ULTRON_DATA/datasets/tokenizer_dev/train.jsonl",), local=True,
        description="Europarl English sample + CPython stdlib (pipeline testing only)."),
    "local_dev_heldout": DatasetSource(
        name="local_dev_heldout", license="Europarl (no known restrictions) + PSF", kind="jsonl",
        files=("C:/ULTRON_DATA/datasets/tokenizer_dev/heldout.jsonl",), local=True,
        description="Held-out part of local_dev."),
}


def pick_files(source: DatasetSource, span=None) -> list[str]:
    """The source's files, or only files[start:end] when a mix gives `files: [start, end]`.

    A second build can then read only files the first one never opened, so no
    document is trained on twice.
    """
    if span is None:
        return list(source.files)
    start, end = span
    if not (0 <= start < end <= len(source.files)):
        raise ValueError(f"{source.name}: files {span} is outside its {len(source.files)} files")
    return list(source.files[start:end])


def local_path(source: DatasetSource, file: str, root: Path) -> Path:
    if source.local:
        return Path(file)
    return root / source.name / file.rsplit("/", 1)[-1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(source: DatasetSource, root: Path, log=print) -> list[Path]:
    """Download (or resume) every file of a source. Returns local paths."""
    out = []
    for url in source.files:
        dest = local_path(source, url, root)
        if source.local:
            out.append(dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        manifest = dest.with_suffix(dest.suffix + ".manifest.json")
        if manifest.exists() and dest.exists():
            log(f"already downloaded: {dest.name}")
            out.append(dest)
            continue
        part = dest.with_suffix(dest.suffix + ".part")
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "ultron-data-pipeline"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = have + int(resp.headers.get("Content-Length", 0))
            mode = "ab" if have and resp.status == 206 else "wb"
            done = have if mode == "ab" else 0
            last = 0.0
            with part.open(mode) as f:
                for chunk in iter(lambda: resp.read(1 << 20), b""):
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 10:
                        last = time.time()
                        rate = (done - have) / max(1e-6, last - t0) / 1e6
                        log(f"  {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB  ({rate:.1f} MB/s)")
        part.rename(dest)
        info = {"source": source.name, "url": url, "license": source.license, "bytes": dest.stat().st_size,
                "sha256": _sha256(dest), "downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "llm_generated": source.llm_generated}
        manifest.write_text(json.dumps(info, indent=2))
        log(f"downloaded {dest.name}: {info['bytes'] / 1e6:,.1f} MB in {time.time() - t0:,.0f}s")
        out.append(dest)
    return out


def iter_documents(source: DatasetSource, root: Path, files: list[str] | None = None) -> Iterator[str]:
    """Yield raw document texts, streaming (never the whole file in memory)."""
    for url in files or source.files:
        path = local_path(source, url, root)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run scripts/download_data.py {source.name}")
        if source.kind == "txt":
            yield from _iter_txt(path, source.separator)
        elif source.kind == "jsonl":
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    if source.keep_field is None or row.get(source.keep_field) in source.keep_values:
                        yield row[source.text_field]
        elif source.kind == "parquet":
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1000, columns=[source.text_field]):
                yield from batch.column(0).to_pylist()
        else:
            raise ValueError(f"unknown kind {source.kind}")


def _iter_txt(path: Path, separator: str | None) -> Iterator[str]:
    if separator is None:
        yield path.read_text(encoding="utf-8", errors="replace")
        return
    buf = ""
    with path.open(encoding="utf-8", errors="replace") as fh:
        for block in iter(lambda: fh.read(1 << 20), ""):
            buf += block
            parts = buf.split(separator)
            buf = parts.pop()
            yield from parts
    if buf.strip():
        yield buf
