# Mind the Market Gap – analysis code (BUSI1783)

Data: ISSP Research Group (2023) Environment IV – ISSP 2020, ZA7650 v2.0.0 (https://doi.org/10.4232/1.14153).
The raw ISSP file is NOT included (GESIS terms of use). Download it from GESIS after registering.

Run in order (Python 3.13; pandas, numpy, statsmodels, scikit-learn, matplotlib):

    python 01_clean.py path/to/ZA7650_v2-0-0.csv output/
    python 02_prechecks.py output/
    python 03_optimiser_check.py output/
    python 04_figures_ch2_ch3.py output/
    python 05_models.py output/ path/to/ZA7650_v2-0-0.csv
    python 06_cluster.py output/
    python 07_figures_ch4.py output/

01 recodes missing values, builds scales, reports reliability and the sample flow, and centres variables.
02 reports the ICCs and the first random-slope fit. 03 compares optimisers for the random-slope model. 04 draws the Chapter 2-3 figures.
05 fits M0-M3, the robustness checks and country slopes (GDP from World Bank WDI NY.GDP.PCAP.PP.KD; Taiwan from IMF WEO, bridged via Korea).
06 runs Ward clustering with silhouette scores and leave-one-out stability. 07 draws the Chapter 4 figures.
