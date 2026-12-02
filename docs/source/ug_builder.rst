:html_theme.sidebar_secondary.remove: true

.. _setup-builder:

Build your study
================

.. include:: _ribbon.rst

.. rst-class:: md-lead

Describe your problem once. The builder writes every dictionary (``system``, ``models``,
``insilicos``, ``iden_opt``, ``gsa``, ``des_opt``) and a ``run.py`` that runs the whole study, and
it tells you what to change and why.

How to use it
-------------

1. **Tab 1, your problem.** Answer a few questions about the measurements, the model, the
   parameters and the process. The diagnosis on the right shows what the builder concludes.
2. **Tabs 2 to 4: system, models, insilicos.** Enter your inputs, outputs and parameters. Each tab
   gives advice for its dictionary, with a button that applies it, and checks what you type.
3. **Tabs 5 to 7: iden_opt, gsa, des_opt.** The settings come pre-filled with the advice, and each
   row says why. Change any value to override it; ↺ brings the advice back.
4. **Tab 8, run.py.** Copy the script, save it next to your model file and run it.

The number on a tab counts the recommendations and errors still open there.

.. raw:: html

   <div class="mdw" data-widget="study"></div>

.. _builder-rules:

What the advice is based on
---------------------------

.. list-table::
   :widths: 24 38 38
   :header-rows: 1

   * - **The builder looks at**
     - **How it measures it**
     - **What it changes**
   * - The design space
     - The number of decision variables (tii, levels, switching times, free sampling times)
     - ``stps`` and ``sp``; PS or DEPS; ``pps``; the number of parallel searches
   * - Process constraints
     - How much of the batch the switches and samples take up (``offt``), how much of the range
       rising or falling levels take up (``offl``), dead time, inputs that can only ramp, input
       ranges over two decades
     - Warns when the optimiser has almost no room; LPF for inputs that ramp; ``t_r`` below half
       the smallest ``offt``
   * - How rugged the design criterion is (non-convexity of the design space)
     - Switching times that can trade places, sampling times that can be swapped, rival models, flat
       directions of an ill-conditioned Fisher matrix, more than 15 decision variables
     - A global search (DEPS) and more independent searches when the criterion is rugged
   * - The parameter space (non-convexity of the fit)
     - The starting guess, the width of the bounds in decades, guesses on a bound, the number of free
       parameters
     - The optimiser (``meth``), random starts (``ms``), ``par_d`` of the sensitivity analysis,
       parameters to fix
   * - The model structure
     - Smooth, stiff or non-smooth outputs; parameters that act together (k₀ and Eₐ, products,
       ratios); how many states are measured; how the model is coupled (``krt``)
     - NMS for non-smooth models; the step size ``eps``; reparametrising Arrhenius terms; ``sensa``
       and ``estima``
   * - Identifiability and conditioning
     - Measurements per free parameter, measured outputs per parameter, cond(M) when you know it
     - The objective ``ob`` and ``var-cov``; D, ORB or SEM; ``conv_rep``; how many preliminary runs
   * - The cost
     - The time of one simulation, the number of cores, how many experiments you can afford
     - ``samp`` of ``gsa`` (to stay near 30 min), ``maxpp`` (to keep a design near an hour),
       ``maxit``, the number of rounds

Each rule follows :doc:`ug_settings`, and every key is documented in :ref:`config-dicts`. The advice
is a sound starting point, not a proof. After the first fit, ``uncert`` reports cond(M) and
``estima`` reports the estimable subset: enter what they show in tab 1 and the advice updates.
