"""Turns Open-Meteo CSV files saved by hand (browser, format=csv) into the files fetch_era5.py expects.
Put the saved files in revision_experiments/ED-10e/manual/ named <Site>_era5.csv (spaces as underscores, e.g. Dumat_al-Jandal_era5.csv),
then run:  .venv/Scripts/python.exe revision_experiments/ED-10e/ingest_manual.py
Each file is checked (10958 days, 1984-01-01 to 2013-12-31, all columns present) and copied to raw_1984_2013/ without overwriting existing files."""
import io, re
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parent
SRC, DST = D / "manual", D / "raw_1984_2013"
NEED = {"era5": 7, "era5_land": 4}
for f in sorted(SRC.glob("*.csv")):
    model = "era5_land" if f.stem.endswith("era5_land") else "era5"
    lines = f.read_text(encoding="utf-8-sig").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("time,"))
    d = pd.read_csv(io.StringIO("\n".join(lines[i:])))
    d.columns = [re.sub(r"\s*\(.*\)$", "", c) for c in d.columns]
    d["time"] = pd.to_datetime(d["time"])
    ok = len(d) == 10958 and d.time.min() == pd.Timestamp("1984-01-01") and d.time.max() == pd.Timestamp("2013-12-31") and d.shape[1] == NEED[model] + 1
    out = DST / f.name
    print(f.name, "OK" if ok else f"BAD rows={len(d)} cols={list(d.columns)}", "(exists, kept)" if out.exists() else "")
    if ok and not out.exists():
        d.to_csv(out, index=False)
