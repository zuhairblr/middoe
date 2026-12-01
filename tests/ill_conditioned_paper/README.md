# Ill-conditioned systems paper: case studies

> Written for, and checked with, **MIDDoE 1.1.0** (`pip install middoe==1.1.0`). Later MIDDoE versions
> come with their own case studies; with another version the options or the numbers may differ. This
> part of MIDDoE (design for ill-conditioned systems) grows over the 1.x releases toward the stable 2.0.0.

The two case studies of Tabrizi Z., Leal da Silva W.R., Bezzo F. (2026). *Two novel criteria for
model-based design of experiments in ill-conditioned systems.* Computers & Chemical Engineering 214,
109806. https://doi.org/10.1016/j.compchemeng.2026.109806

The paper introduces two design criteria for parameter precision that do not invert the Fisher
information matrix: **ORB** (orthogonal residual balancing) and **SEM** (spectral entropy
maximisation), `des_opt['pp_ob'] = 'ORB'` / `'SEM'` in `mbdoe_pp`. Every design here also writes the
**run-time log** of its search (`des_opt['conv_rep'] = True`), from which the paper's figures of the
condition number, the information content and the eigenvalue shares are drawn.

| Folder | Paper section | What it does |
|---|---|---|
| `case_study_1_moderately_ill_conditioned/scenario_1_low_noise` | 4.1.1 | a synthetic sloppy benchmark (5 parameters, 1 response); one experiment designed with each of D, E, ORB, SEM, run with 0.5 % noise and fitted (Table 3, Figs. 1-3) |
| `case_study_1_moderately_ill_conditioned/scenario_2_moderate_noise` | 4.1.2 | the same with 5 % noise (Table 4, Figs. 4-7) |
| `case_study_2_severely_ill_conditioned` | 4.2 | the pharmaceutical batch of the MIDDoE paper (singular FIM); two stages of design, experiment, fit and estimability analysis for any of the seven pairings D+D, D+ME, ME+ME, D+ORB, D+SEM, ORB+ORB, SEM+SEM (Table 7, Figs. 8-10) |

Open `runner.ipynb` from its own folder and run all cells, or use the Colab buttons on the
[tutorials page](https://middoe.readthedocs.io/en/latest/tutorials.html#cs-illcond-paper). Every
notebook has a `QUICK` switch in its settings cell: `True` checks the pipeline in minutes with tiny
budgets (not a result), `False` uses the paper's budgets (16 parallel design searches of 50 iterations,
multi-start fits), which take hours on a many-core PC. Case study 1 works in one sub-folder per criterion;
case study 2 writes next to the notebook, so copy its folder once per pairing to compare them.

Background, the algorithms of ORB and SEM, guidelines for choosing a criterion and the layout of the
run-time log: [Ill-conditioned and sloppy systems](https://middoe.readthedocs.io/en/latest/ug_reference.html#pp-illcond) (theory), the *Design* tab of
[Choose the settings](https://middoe.readthedocs.io/en/latest/ug_settings.html) (which criterion) and
[the run-time log](https://middoe.readthedocs.io/en/latest/ug_results.html#convrep-log).
A shorter introduction to the log is tutorial `tests/tutorials/04_design_precision/d_orb_sem_convergence`.
