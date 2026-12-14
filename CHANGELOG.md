# Changelog

The full, formatted changelog is in the documentation:
https://middoe.readthedocs.io/en/latest/changelog.html


## Unreleased

Experiment design: the optimisers stop once they have converged.

- `maxpp`/`maxmd` is now the most iterations a design optimiser may take, not a number it always
  runs. Pattern search and differential evolution stop earlier when the best value has improved by
  less than `ftol` (relative, default 1e-6) over their last iterations; pattern search also stops
  once its step is below `xtol` (default 1e-3) of each variable's range. In tests pattern search
  reached the same design with 40 to 70 % fewer simulations. `ftol = 0` and `xtol = 0` in `des_opt['itr']`
  keep the old behaviour (every iteration). The output says why each search stopped.
- The starting designs of a search follow `np.random.seed`, so a seeded design is reproducible.

## 2.0.2

Fix: forced sampling times inside the run, and sampling groups with different forced samples.

- A designed experiment listed the forced sampling times (`samp_f`) of an output first and last,
  around the designed ones, so a forced time inside the run (`[0, 8, 16]`) came out of time order.
  The sampling times are now sorted.
- Outputs of one sampling group (`samp_s`) all got the forced samples of the first of them. Each
  output now keeps its own forced samples; the group shares its designed sampling times, which keep
  clear of every member's forced samples. `sp` minus the number of forced samples must therefore be
  the same for the outputs of a group; otherwise the design stops with a message saying so.
- Designs whose outputs have the same forced samples at the start and the end of the run (the usual
  case) are unchanged.

## 2.0.1

Fix: parameters the data cannot determine no longer pass the t-test.

- With too few or too uninformative data (an Arrhenius pair measured at one temperature, fewer
  observations than parameters), the pseudo-inverse of a singular information matrix, or a bootstrap
  whose replicates do not move them, gave such parameters tiny intervals and huge t-values.
  `uncert()` now finds the combinations of parameters that leave the predictions unchanged and gives
  every parameter in them an unbounded interval and t = 0, whatever `'var-cov'`; a warning names
  them. `'identifiable'` and `'unseen_groups'` in its results say which, and how many of each group
  to fix. Results of identifiable parameters are unchanged.
- A re-run of the release workflow refreshes the files of an existing GitHub release instead of failing.

## 2.0.0

The stable release. The code is the same as 1.1.9.

- The design for ill-conditioned and sloppy systems that grew over the 1.1 releases is complete and
  stable: the ORB and SEM criteria, their run-time log (`des_opt['conv_rep']`), the `insilicos`
  argument of `mbdoe_pp`, tutorial 4d and the case studies of the ORB/SEM paper.
- The 1.1 line (1.1.0 to 1.1.9) becomes 2.0.0: no change to the API, the dictionaries or the results,
  so studies and notebooks written for 1.1.x run unchanged.

## 1.1.9

Fix: console output on Windows.

- `expera` no longer stops with `UnicodeEncodeError` when its output goes to a file or a pipe on
  Windows (the default cp1252 code page): its "saved to" line printed a check mark, now `[OK]`.
- The log lines of `uncert` (the conditioning diagnostics `cond(Q)~`, `cond(M)~`, `lambda_min(M)~`,
  the bootstrap var-cov line) and of the estimates (`Estimated theta`) are plain ASCII, so they no
  longer print a `--- Logging error ---` traceback there. Plot labels and the UTF-8 summary file
  keep their symbols.

## 1.1.8

Documentation; the code is the same as 1.1.7.

- Build your study: a new step of the onboarding guide (step 4 of 6) with one builder for every
  dictionary. Tab 1 describes the problem: measurements, the model structure (smooth, stiff or
  non-smooth; coupled parameters such as k0 and Ea; how many states are measured; the time of one
  simulation), the parameter space and the process (inputs that can only ramp, costly samples, the
  number of experiments, the cores), and a diagnosis shows what the builder concludes. Each of
  `system`, `models`, `insilicos`, `iden_opt`, `gsa`, `des_opt` and `run.py` has its own tab, with
  advice for that dictionary (and a button that applies it), checks, and the code.
- The advice comes from the design space (decision variables, how tight `offt`, `offl` and the dead
  time make it, how rugged the design criterion is likely to be), the parameter space (width, guesses
  on a bound or at zero, the chance of several minima), the model structure, the identifiability and
  conditioning, and the cost (`samp` and `maxpp` are sized from the time of one simulation).
- `run.py` now runs every round: preliminary runs, then one designed experiment per round, each
  followed by a fit, `estima` when advised, and `save_rounds`; with rival models it designs to tell
  them apart until one passes the P-test.
- The des_opt-only builder of "Choose the settings" and the builder of "Set up a study" are replaced
  by links that open the builder of the matching dictionary (`ug_builder.html#build-iden`, `#build-des`, ...).

## 1.1.7

Documentation; the code is the same as 1.1.6.

- Set up a study: a study builder and advisor. Describe the problem once (inputs, outputs, models,
  parameters, noise, starting guess, smoothness and cost of the model, conditioning) and it writes
  `system`, `models`, `insilicos`, `iden_opt`, `gsa`, `des_opt` and a `run.py` for the first two
  rounds. It recommends every setting from the problem (the size and feasibility of the design space,
  the width of the parameter space, the measurements per parameter, the chance of several minima, the
  conditioning, the cost of the model), says why, and lets any value be overridden; it checks the set-up
  as you type.
- Menus that respond: the top bar turns to frosted glass when the page scrolls and a soft light follows
  the pointer; in the top bar, the left menu and "On this page" a highlight glides to the item under the
  pointer and back to the current one; "On this page" has a marker on the section in view and a line
  that fills as the page is read.

## 1.1.6

Documentation; the code is the same as 1.1.5.

- The logo in the top bar of every page is now the live vector logo: easier to see (thicker lines, the
  lit-up colours in the dark theme), the eye follows the pointer and blinks, the orbits drift, sway as
  the page is scrolled and spin when the pointer is on the logo.

## 1.1.5

Documentation; the code is the same as 1.1.4.

- Front page: the logo is now a live vector drawing, traced from the original: its own colours in the
  light theme and a lit-up version in the dark theme (no white box). The orbits are drawn in, drift,
  lean toward the pointer, turn with the scroll and spin on a click; the eye follows the pointer and
  blinks. The current release stands next to it, large, in the colour of its line.
- The logo as a vector file: `docs/source/_static/middoe-logo.svg`.

## 1.1.4

Documentation; the code is the same as 1.1.3.

- A new front page, full width: a hero with drifting confidence ellipses and the three questions MIDDoE
  answers in turn; the journals the methods are published in; numbers that count up; the three
  questions as animated cards; one round of a study as a code walkthrough that steps through the four
  calls; a spotlight on the ORB and SEM design of 1.1; the paths into the documentation; a closing
  call to get started. Every motion stops with the system setting "reduce motion".

## 1.1.3

Documentation; the code is the same as 1.1.2.

- One look across the site, in the colours of the MIDDoE logo: navy links, crimson on hover, the
  navy-to-crimson-to-coral spectrum on primary buttons, the selected tab, the current step and a reading
  progress bar; text in Inter and code in JetBrains Mono.
- Front page: a link to what is new in 1.1 (ORB and SEM) in the hero.
- Onboarding guide: the steps already taken are filled in on the path at the top of each page.
- Tutorials: a filter by version, by the MIDDoE function a notebook uses, or by words; the learning path
  highlights the group in view.
- Choose the settings, Design tab: a settings builder that writes the `des_opt` dictionary and the
  `mbdoe_pp` / `mbdoe_md` call as you pick the goal, criterion and search.
- Copy buttons on every code block, BibTeX buttons next to every citation, "/" opens the search.
- Changelog as a timeline; a share card for links to the documentation; a page for addresses that do not
  exist (404).
- Dark mode: better contrast of the selected buttons in the interactive figures.

## 1.1.2

Documentation; the code is the same as 1.1.1.

- Key ideas: the figure on ill-conditioned problems is now a schematic that shows what each criterion
  acts on (eigenvalues for D and E, the orthogonal contributions for ORB, the eigenvalue shares for SEM)
  and a scoreboard in which every design wins on its own criterion.
- The "Where to sample" figure no longer flickers when the mouse is over the ORB or SEM button.
- Three styles in the colours of the MIDDoE logo and in a coding font (JetBrains Mono): one for the name
  MIDDoE, one for versions of the 1.0 line, one for versions of the 1.1 line toward 2.0.
- Citation: MIDDoE 1.0, MIDDoE 2.0 (ORB and SEM) and MIDDoE applications, with the conference paper
  under other MIDDoE sources (front page and README). Applications now also list the ACS
  Sustainable Chem. Eng. paper on an ionic-state carbonation model and the doctoral thesis.

## 1.1.1

Documentation; the code is the same as 1.1.0 apart from the `mbdoe_pp` docstring. The 1.1.0 notebooks
are unchanged and stay tied to 1.1.0.

- The design for ill-conditioned systems is part of the MBDoE-PP documentation instead of a page of its
  own: the theory (ill-conditioning, ORB, SEM, cost) with the other criteria in the reference
  background, the choice of a criterion in the Design tab of *Choose the settings*, the options in the
  `des_opt` notes, and the run-time log with the other output files in *Read the results*. The old page
  address redirects there.
- One style for the MIDDoE name and its versions everywhere in the documentation: the same font and
  colour, used for nothing else.
- ORB and SEM are described with the formulation of their paper (scaled sensitivities, screening,
  deflation, harmonic mean; eigenvalue filtering, normalisation, normalised Shannon entropy), also in the
  `mbdoe_pp` docstring.
- Key ideas: ORB and SEM in the glossary and in the "Where to sample" figure (live, with their own
  buttons and values), and a new interactive figure, *A sloppy model*, on the eigenvalue spectrum of the
  Fisher matrix under D, E, ORB and SEM.

## 1.1.0

Design for ill-conditioned and sloppy systems: case studies, a tutorial and documentation. The code of
the criteria is the same as in 1.0.0; only the `mbdoe_pp` docstring changed.

- New folder `tests/ill_conditioned_paper`: the two case studies of Tabrizi, Leal da Silva and Bezzo
  (2026), *Two novel criteria for model-based design of experiments in ill-conditioned systems*,
  Computers & Chemical Engineering 214, 109806, as commented notebooks. Case study 1 (a sloppy
  benchmark; one experiment designed with each of D, E, ORB and SEM; 0.5 % and 5 % noise) and case
  study 2 (a pharmaceutical batch with a singular Fisher matrix; the seven two-stage pairings with
  estimability analysis). Each notebook has a `QUICK` switch and draws the paper's figures from the
  run-time log of the design search.
- New tutorial 4d (`tests/tutorials/04_design_precision/d_orb_sem_convergence`): the run-time log
  (`des_opt['conv_rep']`) of D, ORB and SEM designs, how to read it and what it shows.
- New documentation page *Ill-conditioned and sloppy systems*: when a problem is ill-conditioned, the
  ORB and SEM algorithms step by step (and how MIDDoE computes them), guidelines for choosing a
  criterion, a workflow, and the layout of the run-time log. ORB and SEM added to the criteria of the
  reference page.
- Tutorials page: every notebook carries the version it was written for, shown left of its title
  (1.0.0 or 1.1.0); the case studies are grouped by paper. The new notebooks install `middoe==1.1.0`
  and open from the 1.1.0 release; the 1.0.0 notebooks are unchanged. The design for ill-conditioned
  systems grows over the 1.x releases toward the stable 2.0.0.

## 1.0.0

The first stable release. The code is the same as 0.4.1 apart from `middoe.__version__`.

- The tutorials (`tests/tutorials`) and the paper case studies (`tests/middoe_paper`) are written for,
  and were checked with, MIDDoE 1.0.0. In Google Colab they install `middoe==1.0.0` and fetch their
  model files from the 1.0.0 release, the Colab and GitHub buttons on the tutorials page open the
  notebooks as released with 1.0.0, and each notebook says so if another version is installed. Later
  versions come with their own tutorials and case studies.
- `middoe.__version__` gives the installed version.
- Notebooks are stored without outputs (the simplified estimation runners still had outputs of an
  older version).

## 0.4.1

Python 3.10 to 3.14; the code is unchanged from 0.4.0.

- Python 3.15 is no longer declared as supported. MIDDoE's optimisers come from pymoo, and pymoo
  (with its dependency moocore) has no ready-made packages (wheels) for Python 3.15 yet, so on 3.15
  `pip install middoe` had to compile them and failed without a C compiler. Python 3.15 will be
  added back once pymoo publishes them. 0.3.1 and 0.4.0 listed 3.15; on 3.15 they install only
  where a C compiler is available.

## 0.4.0

A new search for the experiment design: every design it tries meets the design constraints, and
it finds better designs.

- Design (`mbdoe_pp`, `mbdoe_md`): the optimiser no longer handles constraints. It searches a
  vector in [0, 1]^n that is turned into a design meeting every design constraint: input bounds,
  the level change `offl` (rising, falling or either way), `offt` between switches, the gaps
  between sampling times and to forced samples. Switching and sampling times are ordered and their
  minimum gaps hold by construction (stick-breaking), so no candidate design is rejected and
  "no feasible design" can no longer happen. On tutorial 4c this gave designs with about ten times
  larger det(FIM) than 0.3.1 for the same number of evaluations, and differential evolution now
  improves on its starting designs (before, nearly all of its candidates broke a constraint).
- Design: switching times now lie on the simulation grid like sampling times, with `offt` rounded
  up to whole `t_r` steps, so rounding to the grid can no longer bring two switches closer than
  `offt`. `offt` of an input now also applies to the first and last segment (start of the run to
  the first switch, last switch to the end), so no input level lasts less than `offt`.
- Design: settings that cannot all be met (too many levels for `offl` within [min, max], too many
  switches or samples for the batch time) stop with a message naming the input or output.
- Design: faster search. A simulation needed again is reused instead of repeated: when only the
  sampling times of a candidate change, its simulation is the same. With pattern search this
  saved about 40 to 50 % of the simulations on tutorial 4c; the result is unchanged.
- `tolpp`/`tolmd` remain accepted and still have no effect.
- Designs differ from 0.3.x (new search, stricter `offt`).

## 0.3.1

Newer Python and libraries, two fixes to the experiment design, faster simulations.
(0.3.0 was tagged but never published; 0.3.1 is the same release.)

- Python 3.10 to 3.15 (was 3.9 to 3.13), with current numpy, scipy, pandas (including pandas 3)
  and matplotlib. All tutorials were run on Python 3.12, 3.14 and 3.15.
- Requirements: numpy >= 2.0, scipy >= 1.13, pandas >= 2.2, matplotlib >= 3.9, without upper
  limits. `pendulum` and `numdifftools` are no longer installed; MIDDoE never imported them.
- Design (`mbdoe_pp`, `mbdoe_md`): with `const='rel'` consecutive levels of a profile now differ
  by at least `offl`, as the paper describes (S5.3, Table S4). Before, `offl` only applied to
  `'inc'` and `'dec'` profiles, so designs with relaxed profiles can differ from 0.2.x.
- Design: every search also starts from one design that meets the constraints (levels across the
  bounds, switching and sampling times evenly spread), next to the random starting points. Tight
  sampling or level constraints no longer end in "no feasible design".
- Faster simulations: a model file (`krt: 'pys'`) is loaded once and reused while it is unchanged,
  instead of being read and executed again for every simulation. An edited file is still reloaded.

## 0.2.3

Tutorials only; the code is unchanged.

- The sensitivity tutorials read the Sobol indices while the outputs still vary between runs (1 h
  and 2 h). At the end of the batch the outputs barely vary, and the estimates fell outside [0, 1].
  The notebooks now explain why an index below 0 or above 1 is never real.

## 0.2.2

Tutorials and documentation only; the code is unchanged.

- Tutorials page in two parts: tutorials, one per function with notebooks that compare its options
  (estimation and uncertainty; sensitivity of parameters and inputs; estimability; design for
  precision with D, A, E, ME, ORB, SEM and profile/sampling constraints; design for discrimination
  with HR and BFF; cross-validation), and the case studies of the MIDDoE paper.
- Every new tutorial has a `QUICK` switch for a quick check of the set-up.
- Interactive figures for every tutorial.

## 0.2.1

Documentation and package information only; the code is the same as in 0.2.0.

- New documentation front page and a hands-on tutorials page (five notebooks on two real systems, each with an animation; they open in Google Colab).
- Clearer PyPI description, keywords, classifiers and links; the README starts with what MIDDoE does and when to use it.
- `llms.txt`: a plain-text summary of MIDDoE at the root of the documentation site.
- The logo is served from the documentation itself.

## 0.2.0

The code now matches the methods of the MIDDoE paper (Tabrizi et al., *Digital Chemical
Engineering* 17 (2025) 100276), with many bug fixes and more robust parameter estimation.
**Results can differ from 0.1.x.** Main changes in behaviour:

- `parmest` minimises the paper's objectives (eqs. S5–S7, per-point σ); `uncert` reports the same values.
- `iden_opt['tol']` is a relative tolerance for every optimiser; use a tight value such as `1e-8`.
- Design priors are off by default (`des_opt['priors']`) and correctly scaled when on.
- Sobol first-order indices use the Jansen estimator.
- The `'Chi'` objective divides by `max(|y|, σ)`.
- `uncert` uses the system `'unc'` when the `MES_E` column is missing; empty `MES_E` cells are filled the same way.
- A missing `'unc'` gives a clear error in `expera` and a warning in the designs (which assume σ = 1).
- `var-cov='H'` and `'B'` are correct for every optimiser; bootstrap replicate filtering is reported.
- Bootstrap replicates start from the reference estimate plus 4 random starts (`boot_start='mixed'`), about 4x faster than a full multi-start per replicate with the same optima.
- New optimiser options `pscale`, `grad`, `grad_step`, `fnorm`.
- Paper option names (`'G'`, `'Ls'`, `'Ln'`, `'SQP'`, `'NM'`, `'LBFGSB'`, `'CS'`, `'J'`) are accepted.
- `run_postprocessing(..., show=False)` for scripts; optional `true_theta=`.
- `expera` shows a small figure of each new data set and its noise (`insilicos['plt']`, default on).
- gPROMS models (`'gpr'`) work again: they are no longer loaded as a Python file first.
- `des_opt['conv_rep']` now defaults to `False`, and the per-iteration design metrics (FIM metrics and a curvature probe, about as many extra model evaluations as the optimisation itself) are computed only when it is `True`. Designs are unchanged; MBDoE-PP runs about 2x faster by default.
- Tutorial 1 has four short companion notebooks (`tests/tutorials/01_simple/`, variants A–D: relative or absolute noise, Fisher, Hessian or bootstrap uncertainty, fast or multi-start optimiser).
- Plots corrected and extended: 95 % confidence ellipses (were 1σ), physical estimates ± CI per round, error bars, prediction bands, weighted residuals and parity plots, richer Excel reports, design figures displayed from the main process. `iden_opt['plt_s']` controls display for `save_rounds`, `estima` and `validation`; `models['theta_names']` labels parameters.
- Restructured documentation: an onboarding guide, a getting-started page, interactive figures, the full page tree in the side menu and an API reference in workflow order.
- The four case studies of the MIDDoE paper are notebooks in `tests/middoe_paper/` (one folder per case: the notebook and its model files). These and the tutorials open in Google Colab.
