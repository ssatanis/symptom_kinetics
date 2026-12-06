# symptom_kinetics

Linking viral load to symptom scores in individual volunteers from rhinovirus, influenza (H1N1) and SARS-CoV-2 challenge studies. With Arjan Suri and Hana Dobrovolny (TCU).

What is fitted:

* the empirical relation S = aV^q / (V^q + b^q), with parameters shared by a group or specific to each person
* a power of the viral load feeding a symptom compartment, dS/dt = a_i X - gamma S, with a level for samples below the limit and a weight on the person's own viral load vs the group mean
* reference models, permutation of viral loads between people, simulations, transfer between the two RV39 studies, and random-effects versions of the same model
* the same model with the wash placed some hours before the rating and the score read as a rating of the last 24 h, with error added to the viral loads, and with a resolution rate that differs between people
* a viral kinetics model (target, eclipse, infected, virus) with a symptom compartment, for each SARS-CoV-2 participant
* cytokines against virus as the input that drives symptoms

Data sources are in `data/README.md`. The paper is `main.tex` and `supplement.tex`.

```
pip install -r requirements.txt
sh data/get_data.sh
python3 data/build_common_cold.py
python3 data/digitize_killingley.py
cd code
python3 test_model.py
python3 fit_empirical.py
python3 fit_drive.py
python3 benchmarks.py
python3 fit_mixed.py
python3 fit_kinetic.py
python3 forms_summary.py
python3 identifiability.py
python3 robustness.py
python3 check_extraction.py
python3 export_fits.py
python3 figures/make_schematic.py
python3 figures/make_figures.py
python3 figures/make_sup_figures.py
python3 check_numbers.py
python3 check_manuscript.py
```

The full run takes a couple of hours because of the 1000 bootstrap replicates. Use `NBOOT=50` in front of a fit command for a quick pass.
