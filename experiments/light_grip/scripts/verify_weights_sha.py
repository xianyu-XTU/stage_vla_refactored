"""Verify the 8 .pt weights + snapshot copy against manifest.json (size + sha256)."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("action/franka/weight")
snap = Path(sys.argv[2]) if len(sys.argv) > 2 else None

man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["weights"]
print("%-20s %9s %9s %-6s %s" % ("action", "size", "expect", "match", "sha256(head)"))
print("-" * 72)
bad = 0
for name, meta in sorted(man.items()):
    p = root / meta["file"]
    if not p.exists():
        print("%-20s   MISSING %s" % (name, meta["file"]))
        bad += 1
        continue
    raw = p.read_bytes()
    h = hashlib.sha256(raw).hexdigest().upper()
    ok = (len(raw) == meta["size"]) and (h == meta["sha256"].upper())
    if not ok:
        bad += 1
    print("%-20s %9d %9d %-6s %s" % (name, len(raw), meta["size"], "OK" if ok else "FAIL", h[:16]))

print("")
if snap is not None:
    print("快照副本校验: %s" % snap)
    for meta in man.values():
        a = root / meta["file"]
        b = snap / meta["file"]
        if not b.exists():
            print("  %-24s MISSING in snapshot" % meta["file"])
            bad += 1
            continue
        if hashlib.sha256(b.read_bytes()).hexdigest() != hashlib.sha256(a.read_bytes()).hexdigest():
            print("  %-24s DIFFERS" % meta["file"])
            bad += 1
        else:
            print("  %-24s identical" % meta["file"])
    m2 = snap / "manifest.json"
    print("  %-24s %s" % ("manifest.json", "identical" if m2.exists() and m2.read_bytes() == (root / "manifest.json").read_bytes() else "MISSING/DIFFERS"))

print("")
print("RESULT:", "ALL 8 MATCH" if bad == 0 else "%d PROBLEM(S)" % bad)
sys.exit(0 if bad == 0 else 1)
