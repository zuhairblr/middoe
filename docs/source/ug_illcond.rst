.. _ug-illcond:

Ill-conditioned and sloppy systems
==================================

.. rst-class:: md-lead

When some parameter combinations are well informed by the data and others almost not at all, the
classical design criteria keep adding information where there is already plenty. MIDDoE has two
criteria that target the weak directions, **ORB** and **SEM**, and an optional **run-time log** that
shows what every design search did.

.. admonition:: What is in which version
   :class: tip

   * :md-ver:`v1.0.0` the ``'ORB'`` and ``'SEM'`` criteria of ``mbdoe_pp``, the run-time log
     ``des_opt['conv_rep']`` and the optional ``insilicos`` argument of ``mbdoe_pp``; tutorial
     :ref:`4b <tut-illcond>`.
   * :md-ver110:`v1.1.0` this page; tutorial :ref:`4d <tut-convrep>` on the run-time log; the two
     case studies of the paper as commented notebooks (``tests/ill_conditioned_paper``,
     :ref:`on the tutorials page <cs-illcond-paper>`); the criteria and the log in the
     :doc:`ug_reference`. The code of the criteria is the same as in 1.0.0.

   This part of MIDDoE grows over the 1.x releases toward the stable **2.0.0**.

The methods are those of Tabrizi, Z., Leal da Silva, W.R., & Bezzo, F. (2026). Two novel criteria for
model-based design of experiments in ill-conditioned systems. *Computers & Chemical Engineering*, 214,
109806. https://doi.org/10.1016/j.compchemeng.2026.109806

When is a system ill-conditioned?
---------------------------------

Look at the eigenvalues :math:`\lambda_1 \ge \dots \ge \lambda_{N_\theta}` of the Fisher information
matrix (FIM) :math:`\mathbf{H}_\theta`. Each eigenvalue is the information along one direction of the
parameter space; the matching eigenvector says which combination of parameters that direction is.

* The **condition number** :math:`\kappa = \lambda_{\max} / \lambda_{\min}` measures the imbalance. Below
  about :math:`10^3` the FIM is well-conditioned; above it the problem is **ill-conditioned**; when
  some :math:`\lambda` are numerically zero the FIM is singular, :math:`\kappa = \infty`.
* A model is **sloppy** when its eigenvalues spread over more than three orders of magnitude: a few
  *stiff* combinations are pinned down, many *sloppy* ones can change a lot without changing the
  outputs. A sloppy model can be structurally identifiable and still practically inestimable.

Symptoms in MIDDoE: correlations close to :math:`\pm 1` and huge confidence intervals in
``uncert``, a small estimable subset in ``estima``, and an A-, D-, E- or ME-optimal design that keeps
improving the parameters that are already well known.

The criteria
------------

All criteria use the sensitivities :math:`\mathbf{Q}` of the measured outputs at the sampling times
to the parameters (in MIDDoE always to the scaled parameters :math:`\theta_j / |\theta_{0,j}|`, so the
parameters' units do not matter) and, except ORB, the FIM
:math:`\mathbf{H}_\theta = \mathbf{Q}^\top \boldsymbol{\Sigma}_y^{-1} \mathbf{Q}`.

.. list-table::
   :header-rows: 1
   :widths: 10 34 20 36

   * - ``pp_ob``
     - maximises
     - needs an invertible FIM
     - in an ill-conditioned problem
   * - ``'D'``
     - :math:`\det \mathbf{H}_\theta`, the total information
     - in effect, yes
     - piles information onto the stiff directions
   * - ``'A'``
     - :math:`-\operatorname{tr} \mathbf{H}_\theta^{-1}`
     - yes (:math:`\kappa \ge 10^{12}` is rejected)
     - numerically unstable
   * - ``'E'``
     - :math:`\lambda_{\min}`
     - no, but :math:`\lambda_{\min} \approx 0` gives no direction to improve
     - lifts the weakest eigenvalue, loses total information
   * - ``'ME'``
     - :math:`-\kappa`
     - yes
     - unstable near singularity
   * - ``'ORB'``
     - the harmonic mean of the independent contributions of the parameters
     - **no** (no FIM at all)
     - lifts the weakest *independent* direction, reduces collinearity
   * - ``'SEM'``
     - the normalised entropy of the eigenvalue shares
     - **no**
     - spreads the information evenly over the directions

ORB: orthogonal residual balancing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ORB turns the orthogonalisation that ranks parameters in an estimability analysis into a design
objective.

1. **Screen.** Columns of :math:`\mathbf{Q}` whose norm is at the level of round-off are dropped: those
   parameters have no information in this design.
2. **Deflate.** Take the column with the largest norm. Project every column onto the span of the
   columns taken so far; the residual is what each column adds *independently*. Take the column with
   the largest residual next, and repeat until no independent direction is left. The residual norm of
   the :math:`k`-th column taken is its orthogonal contribution :math:`s_k`.
3. **Aggregate** with the harmonic mean, which the smallest terms dominate:

.. math::

   \psi_{ORB} = \frac{n_{\text{eff}}}{\sum_{k=1}^{n_{\text{eff}}} s_k^{-1}}

A design in which one independent direction stays weak has a small :math:`\psi_{ORB}`, so the search
favours designs that excite every parameter in a way the others cannot imitate.

In MIDDoE: step 2 is computed with a QR decomposition with column pivoting, whose :math:`|R_{kk}|` are
exactly the residual norms :math:`s_k` of the deflation; the screening tolerance is
:math:`\max(N_{tsp}, N_\theta)\,\varepsilon_{\text{machine}}`; :math:`n_{\text{eff}}` (the number of
directions kept) multiplies the paper's :math:`(\sum s_k^{-1})^{-1}`, which does not change the best
design for a given number of directions. The sensitivities are those of the scaled parameters
(:math:`\sigma_{\theta_j} = |\theta_{0,j}|`) and are **not** divided by the measurement standard
deviation: with the same :math:`\sigma` for all samples this is the paper's scaling up to a constant;
with relative errors larger responses weigh more.

SEM: spectral entropy maximisation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

SEM looks at the *shape* of the eigenvalue spectrum.

1. If :math:`\operatorname{tr} \mathbf{H}_\theta \le \varepsilon_{\text{machine}}` the design carries no
   information and :math:`\psi_{SEM} = 0`.
2. Keep the eigenvalues :math:`\lambda_i^+ > \varepsilon_{\text{machine}}` (:math:`n_{\text{eff}}` of them).
3. Turn them into shares :math:`\rho_i = \lambda_i^+ / \sum_k \lambda_k^+`, which sum to one.
4. Their Shannon entropy, normalised by its maximum :math:`\log n_{\text{eff}}` (all shares equal):

.. math::

   \psi_{SEM} = \frac{-\sum_{i=1}^{n_{\text{eff}}} \rho_i \log(\rho_i + \delta)}{\log n_{\text{eff}}} \in [0, 1],
   \qquad \delta = 10^{-15}

:math:`\psi_{SEM} = 1` means the information is spread evenly over all directions. SEM does not control
which parameters end up correlated, and the eigenvector of the weakest direction need not point along
one parameter: several directions can add up to the information on a parameter (case study 1 of the
paper, Fig. 7, and tutorial :ref:`4d <tut-convrep>`).

Cost
~~~~

All criteria need the same simulations, :math:`(1 + N_\theta)` per design for the finite-difference
sensitivities; with an expensive model that is the whole cost. With a cheap model and many parameters
the matrix algebra counts: ORB skips building and decomposing the FIM.

Which criterion?
----------------

The paper's guidelines, from its two case studies:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Situation
     - Choose
   * - :math:`\kappa < 10^3` (well-conditioned)
     - the classical criteria: D, E, ME (or A)
   * - :math:`\kappa \ge 10^3`, or a singular FIM
     - ORB or SEM; they never invert the FIM
   * - the goal is **accuracy**: estimates close to the truth, small correlations, well-centred
       confidence regions
     - ORB, at any noise level
   * - the goal is **as many significant parameters as possible**, uniform precision; or the noise is high
     - SEM
   * - many parameters, a light model
     - ORB (cheaper)

A workflow for ill-conditioned systems:

1. Remove the parameters with no influence at all (structural identifiability; a global sensitivity
   analysis with ``sensa`` is the practical test).
2. With D, E or ME: screen further (``sensa``, ``estima``) until the FIM of the remaining parameters is
   well-conditioned, and design for that subset (``models['mutation']``). With ORB or SEM: design
   directly; they drop non-informative directions themselves, so even step 1 is optional.
3. Run the experiment, run ``estima`` to choose the subset the data support, fit, and repeat until the
   parameters are precise enough or the budget is spent.

.. code-block:: python

   des_opt = {
       'pp_ob': 'ORB',          # or 'SEM'
       'meth': 'PS', 'eps': 1e-5, 'priors': False, 'plt': True,
       'conv_rep': True,        # optional: the run-time log (below)
       'itr': {'maxpp': 50, 'tolpp': 1, 'pps': 50},
   }
   design = mbdoe_pp(des_opt, system, models, insilicos, round=1, num_parallel_runs=4)

.. _ug-convrep:

The run-time log of a design search
-----------------------------------

With ``des_opt['conv_rep'] = True`` (default ``False``), ``mbdoe_pp`` records, after every iteration
of the optimiser, the FIM of the current best design and a probe of the objective's curvature around
it. Each parallel search writes one file, ``design/round_<rr>_<criterion>_worker_<n>.xlsx``, in the
working folder. It works with every criterion, not only ORB and SEM. The log costs about as many
model evaluations as the design itself, so it is off unless asked for.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Sheet
     - One row per
     - Columns
   * - ``Summary``
     - file
     - round, criterion, worker, final objective, number of records
   * - ``Convergence``
     - iteration
     - ``best_obj`` (the minimised value, i.e. minus the criterion), ``condition_number``,
       ``effective_rank``, ``min_eigenvalue``, ``max_eigenvalue``, ``log_det_fim``, ``trace_fim``,
       ``trace_inv_fim``, ``eigval_gini``, ``info_frac_top1`` / ``info_frac_top3`` (share of the
       largest one / three eigenvalues), the eigenvalues
   * - ``ORB_SEM_Metrics``
     - iteration
     - criterion-specific values (e.g. ``orb_cond_scaled``, the entropy terms of SEM)
   * - ``Non_Convexity``
     - iteration
     - a finite-difference probe of the curvature of the objective around the current design
   * - ``FIM_Eigen_Directions``
     - iteration × direction
     - eigenvalue, eigenvector, its components per parameter and, when ``insilicos['theta']`` is given
       to ``mbdoe_pp``, its angle to the direction from the guess to the true parameters

Reading it:

.. code-block:: python

   import numpy as np, pandas as pd
   conv = pd.read_excel('design/round_01_ORB_worker_0.xlsx', sheet_name='Convergence')
   eig = conv.filter(regex=r'^param_\d+_eigenvalue$').to_numpy(float)    # the FIM eigenvalues
   shares = np.sort(eig, axis=1)[:, ::-1] / eig.sum(axis=1, keepdims=True)   # lambda_i / sum
   conv[['generation', 'condition_number', 'log_det_fim']].plot(x='generation', logy=True)

A falling condition number means the search is making the design better conditioned; even shares mean
the information is balanced; flat curves over the last iterations mean more iterations would not help.

Examples
--------

* :ref:`Tutorial 4b <tut-illcond>` :md-ver:`v1.0.0`: correlated Arrhenius parameters, D against ORB and SEM.
* :ref:`Tutorial 4d <tut-convrep>` :md-ver110:`v1.1.0`: the run-time log of D, ORB and SEM on a sloppy
  benchmark.
* :ref:`Case study 1 <tut-sloppy>` :md-ver110:`v1.1.0`: one experiment per criterion (D, E, ORB, SEM), at
  0.5 % and 5 % noise.
* :ref:`Case study 2 <tut-twostage>` :md-ver110:`v1.1.0`: a singular FIM, seven two-stage strategies with
  estimability analysis.
