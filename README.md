# Mind the Market Gap

Code for the MSc Business Analytics dissertation *Mind the Market Gap: A Multilevel Analysis of the Environmental Attitude–Behaviour Gap in Sustainable Consumption across 28 Countries* (BUSI1783, University of Greenwich, 2026–27). Author: Baban Deep Kour.

## What the project does
The project tests how strongly environmental concern predicts sustainable consumption (avoiding products for environmental reasons), how much this link varies across 28 countries, and whether perceived inefficacy and GDP per capita explain the variation. It then groups the countries into five green-market readiness segments.

- **Data:** ISSP 2020 Environment IV (ZA7650 v2.0.0), with an analytic sample of 38,857 respondents in 28 countries
- **Methods:** multilevel linear models with random slopes (statsmodels MixedLM, REML), ordinal and weighted logistic robustness checks, leave-one-country-out estimation, and Ward hierarchical clustering with silhouette scores

## Repository structure
```
scripts/    analysis scripts, run in numbered order
results/    country-level outputs, model tables and figures (no individual-level data)
data/       place the ISSP file here (not included, see data/README.md)
```

## How to reproduce
Python 3.13 is required.

```
pip install -r requirements.txt
python scripts/01_clean.py data/ZA7650_v2-0-0.csv results/
python scripts/02_prechecks.py results/
python scripts/03_optimiser_check.py results/
python scripts/04_figures_ch2_ch3.py results/
python scripts/05_models.py results/ data/ZA7650_v2-0-0.csv
python scripts/06_cluster.py results/
python scripts/07_figures_ch4.py results/
```

| Script | Purpose | Dissertation |
|---|---|---|
| 01_clean.py | Recodes missing values, builds scales, checks reliability, removes incomplete cases, centres variables | Section 3.3–3.4, Table 3.2 |
| 02_prechecks.py | Intraclass correlations and first random-slope fit | Section 3.5 |
| 03_optimiser_check.py | Compares optimisers for the random-slope model | Section 3.6 |
| 04_figures_ch2_ch3.py | Conceptual model, sample-size chart, analysis pipeline | Figures 2.1, 3.1, 3.2 |
| 05_models.py | Models M0–M3, robustness checks, country slopes, GDP merge | Tables 4.2–4.3 |
| 06_cluster.py | Ward clustering, silhouette scores, leave-one-out stability | Table 4.4 |
| 07_figures_ch4.py | Country slopes, GDP scatter, segment panels | Figures 4.1–4.3 |

## Key decisions
- The urban/rural control is left out of the main model because China did not ask it. It is tested in a 27-country robustness check.
- The multilevel models are unweighted. A weighted logistic model is reported as a check (see Chapter 3).
- Random-slope models are fitted with several optimisers, and the solution with the highest likelihood is kept.

## Data citation
ISSP Research Group (2023) *International Social Survey Programme: Environment IV – ISSP 2020*. GESIS, Cologne. ZA7650 Data file Version 2.0.0. https://doi.org/10.4232/1.14153
