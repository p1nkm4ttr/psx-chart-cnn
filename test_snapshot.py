"""The frozen snapshot is still the frozen snapshot (NOTEBOOK.md, 2026-11-07,
review finding 3). Checks, PASS/FAIL per line, exit 0/1:

1. every SHA-256 listed in data/SNAPSHOT.md matches the file on disk;
2. the E1 image files and index match the hashes recorded in the notebook
   (first 16 hex characters: img20 bf4756a4297d094b, img20_novol
   cf6a1776526dd765, index20 543804594c2dd1d7);
3. the folder counts in data/SNAPSHOT.md (raw 144, clean 56) still hold;
4. every file under data/ and known_actions.csv carries the read-only
   attribute, so an accidental write fails at the OS before it lands.

Read-only; writes nothing. Run it before any step that renders, trains or
backtests from the snapshot."""
import hashlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

results = []


def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)


def sha256(path: Path, n: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:n] if n else h.hexdigest()


# 1. manifest hashes
manifest = (ROOT / "data" / "SNAPSHOT.md").read_text(encoding="utf-8")
rows = re.findall(r"^(\S+)\s+([0-9a-f]{64})\s*$", manifest, flags=re.M)
check(len(rows) == 5, f"data/SNAPSHOT.md lists {len(rows)} hashes (expected 5)")
for rel, h in rows:
    p = ROOT / rel
    check(p.exists() and sha256(p) == h, f"{rel} matches its recorded SHA-256")

# 2. E1 image files (recorded in NOTEBOOK.md, E1 result, 2026-11-01)
for rel, h16 in [("images/img20.npy", "bf4756a4297d094b"), ("images/img20_novol.npy", "cf6a1776526dd765"),
                 ("images/index20.parquet", "543804594c2dd1d7")]:
    p = ROOT / rel
    check(p.exists() and sha256(p, 16) == h16, f"{rel} matches the E1 hash {h16}")

# 3. folder counts
check(len(list((ROOT / "data" / "raw").glob("*.parquet"))) == 144, "data/raw holds 144 parquet files")
check(len(list((ROOT / "data" / "clean").glob("*.parquet"))) == 56, "data/clean holds 56 parquet files")

# 4. read-only attribute
writable = [p for p in (ROOT / "data").rglob("*") if p.is_file() and os.access(p, os.W_OK)]
check(not writable, f"every file under data/ is read-only ({len(writable)} writable: {[str(p.relative_to(ROOT)) for p in writable[:5]]})")
check(not os.access(ROOT / "known_actions.csv", os.W_OK), "known_actions.csv is read-only")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
