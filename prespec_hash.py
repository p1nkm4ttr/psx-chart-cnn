"""
Prespecification provenance.

NOTEBOOK.md (the lab notebook) is in git here, but a commit can be amended,
so "this was written before the result" still rests partly on the author's
word. This script closes most of that gap: every
section whose heading says it was prespecified is hashed -- the text
BEFORE its first "**Result" line separately from the whole section -- and
any (heading, hash) pair not yet logged is appended, with a UTC timestamp,
to prespec_log.csv, which IS committed.

    python prespec_hash.py          # append new hashes (run it before each experiment)
    python prespec_hash.py --check  # print which sections' prespec text changed since first logged
    python prespec_hash.py --file reports/confirmatory_spec_2026-10-15.json
                                    # register a prespecification that lives in a FILE (same row format,
                                    # heading 'file:<name>'; confirmatory_read.py --write-spec calls this)

Limits, stated plainly: the log starts on 2026-09-20 and certifies only
that a given prespecification text existed at the logged time; it cannot
retroactively certify sections written before then, and a commit of the
CSV is what makes the timestamp third-party-checkable.
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "NOTEBOOK.md"
LOG = ROOT / "prespec_log.csv"
HEAD = re.compile(r"^(#{2,3}) (.+)$")


def sections(text: str) -> list[tuple[str, str, str]]:
    """(heading, prespec_text, full_text) for every prespecified section."""
    lines = text.splitlines()
    heads = [(i, len(m.group(1)), m.group(2).strip()) for i, l in enumerate(lines) if (m := HEAD.match(l))]
    out = []
    for k, (i, lvl, title) in enumerate(heads):
        if not re.search(r"prespec", title, re.I):
            continue
        j = next((h[0] for h in heads[k + 1:] if h[1] <= lvl), len(lines))
        body = lines[i:j]
        cut = next((n for n, l in enumerate(body) if l.lstrip().startswith("**Result")), len(body))
        out.append((title, "\n".join(body[:cut]).strip(), "\n".join(body).strip()))
    return out


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def register_file(path, log=None) -> bool:
    """Append one row for a prespecification FILE (added 2026-10-12 for the
    confirmatory-read spec, review finding 7): heading 'file:<name>',
    sha256_prespec = sha256_section = the file's bytes, prespec_chars = its
    size. Same columns as the notebook rows so the log stays one table;
    idempotent on (heading, hash). Returns True when a row was appended.
    `log` defaults to prespec_log.csv (tests pass a throwaway copy)."""
    path = Path(path)
    log = LOG if log is None else Path(log)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    heading = f"file:{path.name}"
    rows = []
    if log.exists():
        with log.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    if any(r["heading"] == heading and r["sha256_prespec"] == h for r in rows):
        return False
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_header = (not log.exists()) or log.stat().st_size == 0
    with log.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["logged_at_utc", "heading", "sha256_prespec", "sha256_section", "prespec_chars"])
        if write_header:
            w.writeheader()
        w.writerow({"logged_at_utc": now, "heading": heading, "sha256_prespec": h,
                    "sha256_section": h, "prespec_chars": path.stat().st_size})
    return True


def main() -> int:
    if "--file" in sys.argv:
        target = sys.argv[sys.argv.index("--file") + 1]
        added = register_file(target)
        print(f"prespec_log: file:{Path(target).name} {'appended' if added else 'already registered (same hash)'}")
        return 0
    text = NOTEBOOK.read_text(encoding="utf-8")
    rows = []
    if LOG.exists():
        with LOG.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    seen = {(r["heading"], r["sha256_prespec"]) for r in rows}
    first = {}
    for r in rows:
        first.setdefault(r["heading"], r["sha256_prespec"])
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    new = []
    for title, pre, full in sections(text):
        h = sha(pre)
        if (title, h) in seen:
            continue
        new.append({"logged_at_utc": now, "heading": title, "sha256_prespec": h,
                    "sha256_section": sha(full), "prespec_chars": len(pre)})
    if "--check" in sys.argv:
        for title, pre, _ in sections(text):
            if title in first and first[title] != sha(pre):
                print(f"CHANGED since first logged: {title}")
        print(f"{len(sections(text))} prespecified sections, {len(new)} with unlogged prespec text")
        return 0
    if new:
        write_header = not LOG.exists()
        with LOG.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(new[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(new)
    print(f"prespec_log: {len(new)} new hash(es) appended, {len(rows) + len(new)} total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
