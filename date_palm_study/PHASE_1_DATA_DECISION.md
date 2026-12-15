# Phase 1: Saudi date palm data decision

**Date:** 13 December 2026
**Decision by the plan's rule:** Option A, the regional study. It needs written acceptance from the supervisors.

## The data that will be used

11 regions, harvest years 1999 to 2011, 143 region-years, no gaps. Source: Ministry of Agriculture statistics held by FEWS NET.

The rule asks for at least 10 regions with about 13 years each. The data meet it with 11 regions and exactly 13 years.

With 8 years of history, the test years are 2007 to 2011. That gives 55 test rows. Regions share the same weather years, so the evidence is weaker than 55 independent results.

`build_yield_tables.py` makes every table from the raw files and stops if a check fails.

| File | Content |
|---|---|
| `regional_yield.csv` | 13 regions, harvest years 1996 to 2011, original and corrected values |
| `regional_trees_2017_2018.csv` | Production and fruitful trees by region, GASTAT |
| `national_series.csv` | FAOSTAT 1984 to 2024 with flags and notes |
| `coverage.csv` | Status of every region and year |

## Corrections

| Issue | Evidence | Action |
|---|---|---|
| Production is too low by a factor of 0.9072 | The factor is the short ton to tonne conversion. The ratio to FAOSTAT has this median for all 8 crops tested. After correction, regional date totals match FAOSTAT within 0.04% in every year. | Divide production by 0.90718474 and recompute yield. |
| Years are labelled one year late | FEWS NET's season for "2012" ends in February 2012, and the Saudi agricultural year runs from March to February. The dates were therefore picked in 2011. FAOSTAT's 2011 total agrees. | Harvest year = FEWS NET year minus 1. |

**The year label still has some doubt.** A published review gives the total of 991,546 t as the 2011 season. FAOSTAT gives the same total for 2010. The analysis plan should therefore repeat the main test with the years moved by one, and report both results. An original ministry yearbook for 2010 to 2012 would settle the question.

## Breaks and exclusions

- **1996 to 1998 are left out.** In 1999 the total area rises from about 106,500 to 141,600 ha, and Qassim's area more than doubles. An agricultural census was held in 1999, which is the likely reason.
- **Jazan and Northern Borders are left out.** Their area never reaches 500 ha. This was decided on area, not on yield.
- **Three yield jumps above 40% remain:** Al-Jouf 1999 and 2000, and Tabuk 2005. They stay in the data. The analysis plan should include a run without them.

## Yield definition

- **Regional series to 2011:** tonnes per hectare of harvested area. It is not yield per tree or per bearing tree.
- **GASTAT 2017 and 2018:** production and number of fruitful trees, with no regional palm area. These years cannot be joined to the series. They are for description only.
- **GASTAT 2020 to 2025 bulletins in this folder:** tree counts or production for the largest regions only.
- In the 2017 bulletin, the fruitful trees by region add up to 327,167 fewer than the printed total. The Al-Jouf row is the likely cause. The value is kept as published and flagged.

## Why the national series is not the main study

FAOSTAT marks every year from 1984 to 2023 as official. Other records do not support that reading after 2013.

| Year | Problem |
|---|---|
| 2014 | Production equals the 2015 census area multiplied by the 2009 yield. It is not a measured yield for 2014. |
| 2015 to 2017 | The ministry's 2017 yearbook marks its values as estimates and gives much lower production: 687,571 t for 2015, against 1,038,530 t in FAOSTAT. |
| 2017 | Three totals exist: 754,761 t (ministry), 1,224,192 t (FAOSTAT) and 1,427,506 t (GASTAT survey). |
| 2019 | FAOSTAT has the same production that GASTAT reports for 2018. |
| 2023 | Area rises by 50% in one year. |

The proposal planned to test on 2020 to 2023. Those years fall after these breaks, so a test on them would partly measure changes in the statistics.

## Effect on the proposal

- The main study covers 1999 to 2011, not 1984 to 2023.
- The test years become 2007 to 2011, not 2020 to 2023.
- Fertilizer use exists only as one national total for all crops. FAOSTAT marks it as imputed from 2002. It cannot explain differences between regions.

## Gate 1

- [ ] Raw files saved with link, date and licence. *Files, links and dates are done. FEWS NET is marked public and FAOSTAT is CC BY 4.0. GASTAT and ministry terms are not yet known.*
- [x] Coverage table made: `coverage.csv` for regions, `national_series.csv` for national flags.
- [x] Yield definition and series breaks documented.
- [ ] Option A accepted in writing by the supervisors.

## Sources

Links and checksums for the raw files are in `date_palm_raw/SOURCES.txt`. Agricultural year and census: [FEWS NET country book](https://help.fews.net/fde/v3/kingdom-of-saudi-arabia-country-book). FAOSTAT licence: [FAO database terms](https://www.fao.org/contact-us/terms/db-terms-of-use). The 2011 label in the published review was seen in a search extract only: [Date Palm Status and Perspective in Saudi Arabia](https://www.researchgate.net/publication/283439225_Date_Palm_Status_and_Perspective_in_Saudi_Arabia).
