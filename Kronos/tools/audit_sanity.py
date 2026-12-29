import json, math, sys
from pathlib import Path

p = Path(sys.argv[1])
lines = p.read_text(encoding="utf-8").splitlines()
bad = nonfinite = 0
errs = []

def scan(v):
    global nonfinite
    if isinstance(v, float) and not math.isfinite(v):
        nonfinite += 1
    elif isinstance(v, dict):
        for k, val in v.items():
            if str(k).lower() in {"error", "exception", "traceback", "error_message"} and val:
                errs.append(str(k))
            scan(val)
    elif isinstance(v, list):
        for x in v:
            scan(x)

for i, line in enumerate(lines, 1):
    try:
        rec = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except Exception:
        bad += 1
        continue
    scan(rec)
    ev = str(rec.get("event_type", "")).lower()
    if "error" in ev or "failed" in ev:
        errs.append(f"{ev}@{i}")

print(f"LINES={len(lines)} BAD_JSON={bad} NONFINITE={nonfinite} ERRORS={len(errs)} SAMPLE_ERRS={errs[:5]}")
