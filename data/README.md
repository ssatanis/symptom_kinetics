# data

`get_data.sh` downloads the raw files into `raw/`.

## rhinovirus and flu (common cold project)

aggregated five study set, doi:10.1184/RDL/1502013. only PCS1, PCS3 and PMBC have a daily nasal titer so those are the ones used. the project's data sharing agreement doesn't allow passing the data on, so the raw file and the tidy table aren't in here. `build_common_cold.py` makes `common_cold/common_cold_long.csv` (one row per person per day).

| group | virus | days |
|---|---|---|
| PCS1 | RV39, RV-Hanks | 0 to 5 |
| PCS3 | RV39 | 0 to 5 |
| PMBC | flu A/Texas/36/91 (H1N1) | 0 to 6 |

* `titer`: nasal wash titer, log10 per mL. 0 = not detected. smallest positive value is 0.5 in PCS1, 0.7 in PCS3, 0.67 in PMBC. no titer on day 0 (before inoculation).
* `jackson`: modified jackson score (8 symptoms, 0 to 4 each). `jackson_adj` = jackson minus day 0, floored at 0 (codebook).
* cytokines (`il6`, `il8`, `il1b`, `tnfa`, `ifna`) only from PCS3 and PMBC. PCS1 has IL-8 on a different scale so it's left out.

## covid (killingley et al. 2022)

Killingley et al., Nat Med 28:1031 (2022). the preprint (doi:10.21203/rs.3.rs-1121993/v1, CC BY 4.0) has ext fig 4 as two vector pdfs, so `digitize_killingley.py` reads the points straight from the pdf drawing commands instead of clicking. output is `killingley/killingley_long.csv` with `participant, series, day, value`. participants 1 to 6 got remdesivir, 7 to 18 didn't.

* qPCR is log10 copies/mL, LLOQ 3. the study puts 1.5 for detected below LLOQ and 0 for not detected.
* culture is log10 FFU/mL, LLOQ 1.27 (1 below LLOQ, 0 not detected).
* `symptom` is the daily total (19 symptoms scored 0 to 3, diary 3x a day).
* `day` is where it's plotted. swabs were every 12 h: am swab of day d is plotted at d and was 24d - 8 h after inoculation, pm swab is at d + 0.75 and was 24d + 4 h (from the 112 h and 148 h peak times in the paper). `common.covid_time` converts it.

`killingley/calibration.csv` has the checks for each panel: y residuals under 0.0002, the day 0 tick lands on 0 in all 36 panels, and every marker matches a point. x is calibrated from the axis line (day -2 to 19) since the tick labels in panel b are off by up to a day. the day 28 point past the axis break isn't used. for participants 5 and 15 one nose qPCR zero sits right on top of a culture zero with a gap in the line, so that point comes from the doubled marker.
