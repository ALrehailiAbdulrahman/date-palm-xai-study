"""Compare the regenerated results in rerun_39_panels/ with the saved ones in replication_package/. Only files written after the
rerun started count; the others are listed as not regenerated. Writes rerun_39_panels_comparison.csv."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD, NEW = ROOT / "replication_package", ROOT / "rerun_39_panels"
VOLATILE = ("seconds", "utc", "stamp", "time_s", "date")


def flat(x, key=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if not any(w in k.lower() for w in VOLATILE):
                yield from flat(v, f"{key}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{key}/{i}")
    else:
        yield key, x


def cells(path):
    if path.suffix == ".json":
        return dict(flat(json.loads(path.read_text(encoding="utf-8"))))
    t = pd.read_csv(path, low_memory=False)
    return {(c, i): v for c in t.columns if not any(w in c.lower() for w in VOLATILE) for i, v in enumerate(t[c])}


def number(v):
    return isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_))


def compare(a, b):
    """Largest absolute difference of numbers and the count of other mismatches (text, missing values, missing cells)."""
    worst, other = 0.0, len(a.keys() ^ b.keys())
    for k in a.keys() & b.keys():
        x, y = a[k], b[k]
        if number(x) and number(y) and not (pd.isna(x) or pd.isna(y)):
            worst = max(worst, 0.0 if x == y else abs(float(x) - float(y)))
        elif not (x == y or (pd.isna(x) and pd.isna(y))):
            other += 1
    return worst, other


def main():
    assert compare({"a": 1.0, "b": "x"}, {"a": 1.5, "b": "y"}) == (0.5, 1) and compare({"a": np.nan}, {"a": np.nan}) == (0.0, 0)
    started = (NEW / "rerun_log" / "started").stat().st_mtime
    rows = []
    for old in sorted(p for p in OLD.glob("research/*/results/**/*") if p.suffix in (".csv", ".json")):
        new = NEW / old.relative_to(OLD)
        row = {"file": old.relative_to(OLD / "research").as_posix()}
        if not new.exists() or new.stat().st_mtime <= started:
            row["result"] = "missing" if not new.exists() else "not regenerated"
        elif old.read_bytes() == new.read_bytes():
            row |= {"result": "identical", "largest_difference": 0.0, "other_mismatches": 0}
        else:
            worst, other = compare(cells(old), cells(new))
            row |= {"result": "equal" if worst <= 1e-9 and not other else "DIFFERENT", "largest_difference": worst, "other_mismatches": other}
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "rerun_39_panels_comparison.csv", index=False)
    print(t.assign(step=t.file.str.split("/").str[:3].str.join("/")).groupby(["step", "result"]).size().to_string())
    p = t[t.file.str.match(r"external20261007/results/predictions/[a-z]+_[A-Z]{2}\.csv") & ~t.file.str.contains("wheat_DE")]
    print(f"\nmain predictions: {p.result.isin(['identical', 'equal']).sum()} of {len(p)} panels match")


if __name__ == "__main__":
    main()
