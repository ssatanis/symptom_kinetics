# Data

`get_data.sh` downloads the raw files into `raw/`. Both sources are CC BY 4.0.

## Rhinovirus and flu: CMU Common Cold Project

Aggregated five-study set, doi:10.1184/RDL/1502013. Only PCS1, PCS3 and PMBC measured a daily nasal titer, so those are used. `build_common_cold.py` writes `common_cold/common_cold_long.csv`, one row per person and day.

| group | virus | days |
|---|---|---|
| PCS1 | RV39, RV-Hanks | 0 to 5 |
| PCS3 | RV39 | 0 to 5 |
| PMBC | influenza A/Texas/36/91 (H1N1) | 0 to 6 |

* `titer` is the nasal wash titer, log10 per mL. 0 means not detected, and the smallest positive value is 0.5. Day 0 is pre-inoculation, so it has no titer.
* `jackson` is the modified Jackson score (8 symptoms, each scored 0 to 4). `jackson_adj` subtracts the day 0 score and is floored at 0, following the codebook.
* Cytokines (`il6`, `il8`, `il1b`, `tnfa`, `ifna`) are in pg/mL and only come from PCS3 and PMBC. PCS1 measured IL-8 on a different scale, so it is left out.

## SARS-CoV-2: Killingley et al. 2022

Killingley et al., Nat Med 28:1031 (2022). The preprint (doi:10.21203/rs.3.rs-1121993/v1) has Extended Figure 4 as two vector PDFs. Participants 1 to 6 got remdesivir, and 7 to 18 did not.

`digitize_killingley.py` reads each data point from the PDF drawing commands, so there is no pixel picking. It writes `killingley/killingley_long.csv` with columns `participant, series, day, value`, where series is one of `nose_pcr`, `throat_pcr`, `nose_culture`, `throat_culture` or `symptom`.

* qPCR is in log10 copies/mL. The limit of quantification is 3. The study assigns 1.5 to virus detected below that limit and 0 to virus not detected.
* Culture is in log10 FFU/mL, with a limit of quantification of 1.27. The study assigns 1 to virus detected below that limit and 0 to virus not detected.
* `symptom` is the daily total from the diary.

`killingley/calibration.csv` has the per-panel checks. The y residuals are under 0.0002, and the day 0 tick lands at day 0 in all 36 panels. Every plotted marker matches a data point. The x axis is calibrated from the axis segment between the break marks (day -2 to 19), not from the tick labels, because the label text in panel b is shifted by up to a day in a few panels. The day 28 follow-up, which sits past the axis break, is not used.

For participants 5 and 15 the nose qPCR series has one to three fewer points than the culture series. All of them are zeros, where the two red series overlap and cannot be told apart.
