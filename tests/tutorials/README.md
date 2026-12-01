# MIDDoE tutorials

> Every tutorial is tied to the MIDDoE version it was written for and checked with (column
> *Version*): it installs that version in Colab (`pip install middoe==<version>`) and says so if
> another one is installed. Later MIDDoE versions add their own tutorials; with another version the
> options or the numbers may differ.

Short, heavily explained notebooks, one MIDDoE function each, on two systems: a fed-batch yeast
fermentation (Monod growth, 4 parameters) and a pharmaceutical batch reaction (Arrhenius kinetics,
6 parameters). The paper case studies are in `tests/middoe_paper` (MIDDoE paper) and `tests/ill_conditioned_paper`
(design for ill-conditioned systems). All notebooks open in Google Colab
from the [tutorials page](https://middoe.readthedocs.io/en/latest/tutorials.html).

| Version | Folder | Question | Functions |
|---|---|---|---|
| 1.0.0 | `01_estimation_and_uncertainty` | Fit a Monod model and know how sure you are (every optimiser, objective, covariance method) | `expera`, `parmest`, `uncert`, `save_rounds`, `run_postprocessing` |
| 1.0.0 | `01_simple/a` ... `d` | Five estimation recipes side by side | `iden_opt` settings |
| 1.0.0 | `02_sensitivity/a_kinetic_parameters` | Which kinetic constants shape the product and the impurity? | `sensa` (parameters) |
| 1.0.0 | `02_sensitivity/b_operating_conditions` | Temperature or feed: which operating condition matters? | `sensa` (inputs) |
| 1.0.0 | `03_estimability` | How many of six Arrhenius parameters can four batches support? | `estima` |
| 1.0.0 | `04_design_precision/a_criteria` | Which feeding policy pins down the growth kinetics? D, A, E, ME | `mbdoe_pp` |
| 1.0.0 | `04_design_precision/b_ill_conditioned` | Correlated Arrhenius parameters: ORB and SEM designs | `mbdoe_pp` |
| 1.0.0 | `04_design_precision/c_profiles_and_sampling` | Steps, ramps, monotone feeds, fewer samples: what each rule costs | `mbdoe_pp`, `system` |
| **1.1.0** | `04_design_precision/d_orb_sem_convergence` | A sloppy model: watch D, ORB and SEM designs converge with the run-time log | `mbdoe_pp` (`conv_rep`) |
| 1.0.0 | `05_design_discrimination/a_hunter_reiner` | Monod or Contois? The run that tells them apart | `mbdoe_md` (HR) |
| 1.0.0 | `05_design_discrimination/b_hr_vs_bff` | Is there a maintenance term? HR versus BFF | `mbdoe_md` (HR, BFF) |
| 1.0.0 | `06_validation` | Does the model predict batches it has never seen? | `validation` |

Tutorials 2 to 6 have a `QUICK` switch in their first cell: `True` checks the set-up in minutes with tiny
budgets and a single design, `False` gives the real result.

**How to run:** open `tutorial.ipynb` from its own folder in Jupyter or PyCharm and run all cells.
Each notebook deletes and recreates its own outputs (`data.xlsx`, `error_study/`, plot folders,
`post_processing/`, `iden_results.jac`) on every run. Every notebook ends with the reporting step.
