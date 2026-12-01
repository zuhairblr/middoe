# MIDDoE paper case studies

> Written for, and checked with, **MIDDoE 1.0.0** (`pip install middoe==1.0.0`). Later MIDDoE versions
> come with their own case studies; with another version the options or the numbers may differ.

The two case studies of Tabrizi Z., Barbera E., Leal da Silva W.R., Bezzo F. (2025). *MIDDoE: An MBDoE
Python package for model identification, discrimination, and calibration.* Digital Chemical
Engineering 17, 100276. https://doi.org/10.1016/j.dche.2025.100276

| Folder | Paper section | What it does |
|---|---|---|
| `case_study_1_model_discrimination/scenario_HR` | 4.1 | four rival yeast-growth models, designs with the Hunter-Reiner criterion |
| `case_study_1_model_discrimination/scenario_BFF` | 4.1 | the same with the Buzzi-Ferraris-Forzatti criterion |
| `case_study_2_model_calibration/scenario_1_available_data` | 4.2 | calibration from available data, estimability |
| `case_study_2_model_calibration/scenario_2_sequential_design` | 4.2 | sequential design for parameter precision |

Open `runner.ipynb` from its own folder and run all cells, or use the Colab buttons on the
[tutorials page](https://middoe.readthedocs.io/en/latest/tutorials.html#case-studies). The runs use
the paper's budgets (many parallel cores, hundreds of design iterations and bootstrap samples) and
take hours; lower `num_parallel_runs`, the design iterations and `nboot` for a first run.
