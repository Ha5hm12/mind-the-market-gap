# Data

The raw survey file is **not** included in this repository, because the GESIS terms of use do not allow it to be redistributed.

To reproduce the analysis:

1. Register (free) at GESIS: https://search.gesis.org
2. Download *ISSP 2020 – Environment IV*, study ZA7650, data file version 2.0.0, CSV format (https://doi.org/10.4232/1.14153).
3. Save it in this folder as `ZA7650_v2-0-0.csv`.

Country-level GDP per capita (World Bank WDI indicator NY.GDP.PCAP.PP.KD, constant 2021 international $; Taiwan from the IMF World Economic Outlook) is written directly into `scripts/05_models.py`, so no extra download is needed.
