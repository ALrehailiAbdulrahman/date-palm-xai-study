#!/usr/bin/env bash
# Daily NASA POWER climate for every site in sites.csv, 1984 to 2024. Existing files are kept.
set -u
cd "$(dirname "$0")/.."; out=date_palm_raw/nasa_power; mkdir -p "$out"; bad=0
while IFS=, read -r region site lat lon; do
  [ "$region" = region ] && continue
  f="$out/$(echo "$site" | tr ' ' '_').csv"; [ -s "$f" ] && continue
  curl --ssl-revoke-best-effort -fsS -m 300 --retry 4 --retry-all-errors --retry-delay 5 -o "$f.part" \
    "https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN,WS2M,GWETROOT&community=AG&longitude=$lon&latitude=$lat&start=19840101&end=20241231&format=CSV" \
    && mv "$f.part" "$f" || { echo "FAILED $site"; bad=1; }
done < <(tr -d '\r' < date_palm_study/sites.csv)
ls "$out" | wc -l; exit $bad
