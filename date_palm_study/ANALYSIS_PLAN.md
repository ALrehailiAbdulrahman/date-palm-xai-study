# Analysis plan: climate, soil and date palm yield in 11 Saudi regions

**Student:** Abdulrahman Alrehaili, Islamic University of Madinah
**Version:** 1, 14 December 2026
**Status:** written before any model was fitted to date palm yields

## 1. What was already known when this plan was written

- The yield table had been built and inspected: values by region and year, large yearly jumps, area changes and totals. This showed that yields change slowly and differ between regions.
- The climate and soil tables had been built without using yields.
- No relation between yield and any climate or soil variable had been computed.
- The model code had been run only on made-up yields.
- An earlier study by the same project (39 wheat and maize datasets) found little skill beyond yield history and unstable explanations. It shaped the rules below.

## 2. Questions

1. Does any model estimate regional date palm yield better than past yields alone?
2. Do climate variables add skill beyond year and soil?
3. Which factors lead the SHAP and LIME rankings, and are those rankings more stable than rankings from shuffled yields?
4. Can thresholds, interactions and differences between growth stages be supported by these data?

The task is estimation after the season with known weather. It is not forecasting.

## 3. Data

- **Yield:** tonnes per hectare, 11 regions, harvest years 1999 to 2011 (143 rows), from `regional_yield.csv`. Corrections and exclusions are explained in `PHASE_1_DATA_DECISION.md`.
- **Climate:** NASA POWER daily data for 25 sites in date-growing areas (`sites.csv`), averaged with equal weight within each region. The sites were chosen by the author from general knowledge of date-growing towns. They are not weighted by palm area.
- **Soil:** SoilGrids 2.0, mean of a 0.2 degree box around each site, 0 to 100 cm.

### Predictors

Eleven climate variables for the four growth stages named in the proposal, three soil variables and the harvest year.

| Stage | Variables | Reason |
|---|---|---|
| Flowering, March to April | mean temperature, rain, wind | temperature and rain affect pollination and fruit set |
| Fruit set, May to June | maximum temperature, vapour pressure deficit | heat and dry air on young fruit |
| Development, July to August | maximum temperature, vapour pressure deficit, solar radiation | heat, water demand and energy during fruit growth |
| Ripening, September to October | mean temperature, humidity, rain | humidity and rain damage ripening fruit |
| Fixed | soil pH, clay, organic carbon | named in the proposal |

The reasons are general expectations about date palm. The thesis will cite a source that was read for each one.

Each climate variable is expressed as a departure from the region's own 1984 to 1998 mean, in standard deviations. Rain is log-transformed first. This reference period ends before the first study year.

### Proposal variables that are not used, and why

- **The other proposed features (82 in total):** 143 rows cannot support them.
- **Sand:** nearly the mirror image of clay.
- **Heat units:** almost a sum of the temperature variables already included.
- **Fertilizer:** one national value per year for all crops, so it cannot be separated from the year. One extra run adds national nitrogen use and reports any change.
- **Soil salinity:** no usable source was found. The global map of Ivushkin et al. (2019) shows no saline land at any Qassim or Al-Ahsa site and may use the same code for missing data. Salinity is discussed from the literature only.
- **Irrigation and cultivar:** no regional yearly data were found.

Soil has one fixed value per region, so 11 regions give 11 soil values. A soil effect cannot be separated from any other lasting difference between regions. No soil driver will be claimed.

## 4. Models

Each model predicts the departure of yield from a history value, which is then added back.

- **Two main models:** Random Forest and ridge regression, each with all predictors. Ridge replaces the plain linear regression of the proposal because the predictors are correlated and the rows are few.
- **Secondary models:** XGBoost and support vector regression.
- **Controls for each model:** year only, and year plus soil.
- **Baselines:** mean of all earlier years, mean of the last five years, last year's yield, and linear trend.

**Settings** are chosen inside the training years only, by predicting the last two training years one after the other. The options are the history value (all-year mean, five-year mean, last year), the size of the correction (0.25, 0.5 or 1) and the small grids in `models.py`. This replaces the Optuna search in the proposal. A small fixed grid suits this sample and gives the same answer every time.

## 5. Main test

Each year from 2007 to 2011 is predicted by a model fitted to earlier years only. Training rows start in 2001. This gives 55 test rows. The main measure is RMSE. MAE, MAPE, R² and RMSE as a percentage of mean yield are also reported, beside the proposal targets (R² above 0.75, errors below 15%).

A high R² is possible without any skill, because regions differ in their mean yield. The comparison with baselines decides, not R².

### Rule for skill

A model **has skill** if all of these hold against **each** of the four baselines:
1. Its RMSE is lower.
2. The 97.5% interval of the RMSE difference is above zero (5,000 resamples of regions). The interval is wider than 95% because there are two main models.
3. Its error is lower in at least 4 of the 5 test years.

A model **has climate skill** if it has skill and also meets the same three conditions against its year-plus-soil control.

The conclusion rests on the two main models, and both results are always reported. If only a secondary model passes, the text says so and treats it as a lead to test, not as a finding.

### Checks

- **Year label:** the main test is repeated with the weather of the following year, which is the other reading of the FEWS NET label. If the conclusion differs between the two readings, no climate conclusion is drawn.
- **Wrong season:** the test is repeated with the weather of the year before. Climate skill that survives this is not credited to the season.
- **Data jumps:** repeated without Al-Jouf 1999 and 2000 and Tabuk 2005.
- **Leave-one-out:** reported because the proposal promised it. Later years inform earlier ones there, so it is not used for conclusions.

## 6. Explanations

The code for this section is not written yet. It will follow these rules and will be tested on made-up yields before it is run on real ones.

Explanations are computed whether or not skill is found. Without skill they describe the model, not the crop.

- **SHAP:** for both main models and the 55 test rows, on the predicted departure. Rankings are reported with and without the year, for single variables and for groups (each growth stage, soil, year). Groups are also averaged per variable because they differ in size.
- **LIME:** 5,000 samples and three seeds for each test row. How well LIME fits the model is reported first.
- **Other learners:** agreement between Random Forest, ridge and XGBoost rankings.
- **Stability:** 30 refits on resampled regions explain the same test rows. Reported: overlap of the five leading factors, how often each factor is in the top five, how often its direction is the same, rank correlation of the full list, and the share of total importance held by the top five.
- **Reference levels:** the same procedure on 19 sets of yields shuffled among the years of each region, and on made-up yields with known drivers.

### Rule for a stable factor

A factor is **stable** if all of these hold:
1. It is in the top five in at least 80% of the refits.
2. Its direction is the same in at least 90% of the refits.
3. Its top-five frequency is higher than in all 19 shuffled sets.

Only a stable factor from a model with climate skill may be called a *possible driver*. No causal claim is made in any case.

## 7. Thresholds, interactions and growth stages

- A threshold is the break point of a two-segment line fitted to SHAP values against the variable, with its 5th to 95th percentile range over the 30 refits.
- It is **established** only if the factor is stable and that range covers less than one third of the observed range of the variable. Otherwise it is reported as not established.
- Interactions are reported for the three largest SHAP interaction pairs with the same refits, as description only.
- Growth stages are compared by the summed and per-variable importance of their group, with the range over refits.

## 8. What will be reported

Every result above is reported, including failures. Any change from this plan is logged with its date and reason in `DEVIATIONS.md`. Analyses added later are labelled exploratory.

## 9. Limits known in advance

- There are 55 test rows but only 5 test years, and regions share weather, so the evidence is thinner than the row count suggests.
- Yields are official statistics from sample surveys, with unknown error.
- NASA POWER describes areas of about 50 km and does not represent oasis conditions or irrigation.
- Results from 1999 to 2011 may not hold today.

## 10. Test of the rule on made-up yields

The code was run on made-up yields with region levels, yearly noise and two known climate drivers with straight-line effects. Each row is 24 runs. `synthetic_rule_check.csv` has the full table.

| Share of yearly variation caused by climate | Random Forest shows climate skill | Ridge shows climate skill | At least one does |
|---|---|---|---|
| 0% | 0% | 0% | 0% |
| 30% | 0% | 0% | 0% |
| 60% | 21% | 21% | 25% |
| 90% | 46% | 100% | 100% |

- The rule gave no false climate finding in 24 runs without a signal. With 24 runs, the true rate could still be as high as about 12%.
- The rule usually misses effects that cause 60% or less of the yearly variation. **Failing the rule is therefore not evidence that climate has no effect.** The text will say "not detected with these data".
- Ridge is favoured here because the made-up effects are straight lines.
- The first version of the rule had one main model (Random Forest) and a 95% interval. This test showed that ridge finds strong straight-line signals more often, so ridge was added as a second main model and the interval was widened. No real yield was used in that choice. The first table is kept in `synthetic_rule_check_v0.csv`.

## 11. Files fixed with this plan

SHA-256 values. Software: Python 3.10 with the versions in `requirements.txt`.

| File | SHA-256 |
|---|---|
| `models.py` | `38e8f2aaa43d49adbaffcbbf2f81d8ac7254c80554956a5c1acd374e994fe00f` |
| `build_features.py` | `ade58d91b00b493d9cc89c5452a6321d3c21c57e6dced1fa14481011a5c47abe` |
| `build_yield_tables.py` | `0ff25a2caafafd29c615f1b85a1669472835ac5bb4924b09f9b76cb659798c53` |
| `sites.csv` | `f91409960094e15817ecad4b653dc188b4a324786bb0d3737dd7a42f706d3331` |
| `regional_yield.csv` | `0fc56fd667ab87f7b097d3bff967a871b1335cbfaaeecf6f28c6b22a50a31a78` |
| `weather_anomalies.csv` | `272a37457ee98103b5ec26c4de965654ff1f13f19111572e35836ea74c25918a` |
| `soil_regions.csv` | `bc925a0e60ffaab5315388b05941d8132c0bcafbfa4f0df3754e20340f24df30` |
| `synthetic_rule_check.csv` | `2343d8d7025b033778327833a5fb3f8f3e4e1db5526dbfb36cb603845270c8bb` |
| `PHASE_1_DATA_DECISION.md` | `d9d6ea13b71945517d73096035ce777826234f9512da1846516afd49cb2a37ac` |
| `requirements.txt` | `272ecf8990a06d1954329a4f9aa34d84208b140e2f1d930286439f001b10d151` |
