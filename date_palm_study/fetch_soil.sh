#!/usr/bin/env bash
# SoilGrids 2.0 tiles (0.2 degree box around every site), five depths to 1 m. Existing files are kept.
set -u
cd "$(dirname "$0")/.."; out=date_palm_raw/soilgrids; mkdir -p "$out"
get() { # property depth site lat lon
  f="$out/$3_$1_$2.tif"; [ -s "$f" ] && return
  box=$(awk -v a="$4" -v o="$5" 'BEGIN{printf "&SUBSET=long(%.3f,%.3f)&SUBSET=lat(%.3f,%.3f)",o-.1,o+.1,a-.1,a+.1}')
  curl --ssl-revoke-best-effort -fsS -m 120 --retry 4 --retry-all-errors --retry-delay 4 -o "$f.part" \
    "https://maps.isric.org/mapserv?map=/map/$1.map&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID=$1_$2_mean&FORMAT=image/tiff$box&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/4326" \
    2>/dev/null && mv "$f.part" "$f" || echo "FAILED $f"
}
export -f get; export out
tr -d '\r' < date_palm_study/sites.csv | tail -n +2 | while IFS=, read -r region site lat lon; do
  for p in phh2o clay sand soc; do for d in 0-5cm 5-15cm 15-30cm 30-60cm 60-100cm; do echo "$p $d $(echo "$site" | tr ' ' '_') $lat $lon"; done; done
done | xargs -P 4 -L 1 bash -c 'get "$@"' _
rm -f "$out"/*.part; echo "$(ls "$out"/*.tif | wc -l) of 500 files"
