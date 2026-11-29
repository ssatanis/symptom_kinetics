"""Tidy the Common Cold Project data into one long table.

Input is the aggregated five-study file (FIVE_STUDY_DATA.xlsx) from CMU
KiltHub. Only three studies measured the daily nasal virus titer:

  PCS1  rhinovirus 39 and rhinovirus Hanks, days 1 to 5
  PCS3  rhinovirus 39, days 1 to 5
  PMBC  influenza A/Texas/36/91 (H1N1), days 1 to 6

so those are the ones kept. Day 0 is the baseline taken before inoculation
(no titer was taken that day). PCS1 also has IL-8 for a subset, on a
different scale from PCS3, so cytokines are only compared within a study.
Missing values are "#NULL!" in the sheet.

Columns of the output, one row per participant and day:
  titer        nasal wash virus titer, log10 per mL, 0 means not detected
  jackson      modified Jackson score (8 symptoms, each 0 to 4)
  jackson_adj  jackson minus the day 0 score, floored at 0 (codebook rule)
  mucus        mucus weight (g)
  ifna, il1b, il6, il8, tnfa   nasal cytokines (pg/mL), PCS3 and PMBC only
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "common_cold" / "FIVE_STUDY_DATA.xlsx"
OUT = ROOT / "data" / "common_cold"

STUDY = {1: "PCS1", 3: "PCS3", 4: "PMBC"}
VIRUS = {"rv39": "RV39", "hanks": "RV-Hanks", "flu": "H1N1"}
CYTO = ["ifna", "il1b", "il6", "il8", "tnfa"]


def main():
    raw = pd.read_excel(RAW).replace("#NULL!", np.nan)
    raw = raw[raw["study.id"].isin(STUDY)].copy()
    raw["virus"] = None
    for col, name in VIRUS.items():
        raw.loc[pd.to_numeric(raw[col]) == 1, "virus"] = name
    raw = raw[raw["virus"].notna()]

    rows = []
    for _, r in raw.iterrows():
        last = 6 if r["virus"] == "H1N1" else 5
        for day in range(0, last + 1):
            row = dict(subject=int(r["subj_id"]), study=STUDY[r["study.id"]], virus=r["virus"], day=day,
                       infected=pd.to_numeric(r["post.infected"]),
                       titer=pd.to_numeric(r.get(f"q{day}.nastitr", np.nan)) if day > 0 else np.nan,
                       jackson=pd.to_numeric(r.get(f"q{day}.jacksn_scr", np.nan)),
                       jackson_adj=pd.to_numeric(r.get(f"q{day}.jacksn_scr_adj", np.nan)) if day > 0 else 0.0,
                       mucus=pd.to_numeric(r.get(f"q{day}.mucwt", np.nan)))
            for c in CYTO:
                row[c] = pd.to_numeric(r.get(f"q{day}.{c}_nas", np.nan)) if r["study.id"] != 1 else np.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "common_cold_long.csv", index=False, float_format="%.4g")

    post = df[df.day > 0]
    shed = post.groupby("subject").titer.apply(lambda s: (s > 0).sum())
    meta = df.groupby("subject")[["study", "virus", "infected"]].first().join(shed.rename("days_shedding"))
    summary = meta.groupby(["study", "virus"]).agg(
        n=("infected", "size"), infected=("infected", "sum"),
        shed_1plus=("days_shedding", lambda s: int((s >= 1).sum())),
        shed_3plus=("days_shedding", lambda s: int((s >= 3).sum())))
    summary.to_csv(OUT / "summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
