# symptom_kinetics

Linking viral load to symptom scores in individual volunteers from rhinovirus, influenza (H1N1) and SARS-CoV-2 challenge studies. With Arjan Suri and Hana Dobrovolny (TCU).

What is fitted:

* the empirical relation S = aV^q / (V^q + b^q), with parameters shared by a group or specific to each person
* the same relation feeding a symptom compartment, dS/dt = aV^q - gamma S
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
python3 fit_kinetic.py
python3 identifiability.py
python3 robustness.py
python3 export_fits.py
python3 figures/make_schematic.py
python3 figures/make_figures.py
python3 figures/make_sup_figures.py
python3 check_numbers.py
python3 check_manuscript.py
```

The full run takes a couple of hours because of the 1000 bootstrap replicates. Use `NBOOT=50` in front of a fit command for a quick pass.
