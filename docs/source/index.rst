:html_theme.sidebar_secondary.remove: true
:html_theme.sidebar_primary.remove: true

.. meta::
   :description: MIDDoE is a Python package for model-based design of experiments (MBDoE), parameter estimation, uncertainty analysis and model discrimination for dynamic (ODE) models.
   :keywords: design of experiments, MBDoE, optimal experimental design, parameter estimation, model discrimination, Fisher information, sensitivity analysis, estimability, kinetic modelling, Python

MIDDoE
======

.. raw:: html

   <section class="md-hero md-land">
     <div class="md-land-bg" aria-hidden="true">
       <svg viewBox="-300 -300 600 600" preserveAspectRatio="xMidYMid slice">
         <g class="md-orbit">
           <ellipse rx="280" ry="110" transform="rotate(-24)"/>
           <ellipse rx="200" ry="78" transform="rotate(-22)"/>
           <ellipse rx="124" ry="48" transform="rotate(-20)"/>
           <ellipse class="md-orbit-in" rx="58" ry="24" transform="rotate(-18)"/>
         </g>
       </svg>
     </div>
     <div class="md-hero-text">
       <img class="md-hero-logo" src="_static/middoe-logo.png" alt="MIDDoE logo">
       <a class="md-new" href="ug_reference.html#pp-illcond"><span class="md-ver md-ver-110">1.1</span><span>ORB and SEM: design for ill-conditioned systems</span><span class="md-arrow" aria-hidden="true">→</span></a>
       <p class="md-land-title" role="heading" aria-level="2">Experiments that make your model <span class="md-shine">trustworthy</span>.</p>
       <p class="md-ask"><span class="md-ask-l">MIDDoE tells you</span>
         <span class="md-rot" aria-live="polite">
           <span class="md-on">which model is right.</span>
           <span>how sure the parameters are.</span>
           <span>which experiment to run next.</span>
         </span></p>
       <p class="md-hero-sub">Model identification, discrimination and design of experiments for dynamic models,
         in Python: describe your process in plain dictionaries and call one function per step.</p>
       <div class="md-hero-cta">
         <a class="md-cta md-cta-primary" href="user_guide.html">Get started <span aria-hidden="true">→</span></a>
         <a class="md-cta" href="tutorials.html">Hands-on tutorials</a>
         <a class="md-cta md-cta-ghost" href="api.html">API</a>
       </div>
       <div class="md-install"><code>pip install middoe</code><button type="button" class="md-copy" data-copy="pip install middoe" aria-label="Copy the install command">Copy</button></div>
     </div>
     <div class="md-hero-art md-tilt"><div class="mdw md-hero-anim" data-widget="hero"></div></div>
   </section>

   <div class="md-proof">
     <span class="md-proof-l">Methods published in</span>
     <span>Digital Chemical Engineering</span>
     <span>Computers &amp; Chemical Engineering</span>
     <span>Ind. Eng. Chem. Res.</span>
     <span>ACS Sustainable Chem. Eng.</span>
   </div>

   <div class="md-stats">
     <div><b data-count="3">3</b><span>questions it answers</span></div>
     <div><b data-count="12">12</b><span>functions, one per step</span></div>
     <div><b data-count="6">6</b><span>dictionaries describe a study</span></div>
     <div><b data-count="23">23</b><span>notebooks that run in the browser</span></div>
   </div>

   <div class="md-sec-head">
     <p class="md-eyebrow">What it does</p>
     <p class="md-sec-title" role="heading" aria-level="2">Three questions, one package</p>
     <p class="md-sec-sub">Every study is a loop of experiments and fits. MIDDoE closes the loop: the model itself chooses the next experiment.</p>
   </div>

   <div class="md-q3">
     <a class="md-q" href="ug_interactive.html#ia-discrim">
       <svg class="md-qart md-q-disc" viewBox="0 0 240 120" aria-hidden="true">
         <line class="md-qa" x1="14" y1="104" x2="230" y2="104"/>
         <path class="md-qc md-qc1" d="M14,100 C70,98 110,62 226,22"/>
         <path class="md-qc md-qc2" d="M14,100 C70,99 130,86 226,62"/>
         <line class="md-qgap" x1="196" y1="33" x2="196" y2="70"/>
         <circle class="md-qpt" cx="196" cy="33" r="4.5"/><circle class="md-qpt md-qpt2" cx="196" cy="70" r="4.5"/>
         <text class="md-qtx" x="190" y="94" text-anchor="end">design here</text>
       </svg>
       <p class="md-q-t">Which model is right?</p>
       <p class="md-q-d">Several candidate models? MIDDoE designs the experiment where they disagree most, then ranks them by probability.</p>
       <span class="md-q-fn">mbdoe_md · BFF · HR · P-test</span>
     </a>
     <a class="md-q" href="ug_results.html">
       <svg class="md-qart md-q-prec" viewBox="0 0 240 120" aria-hidden="true">
         <line class="md-qa md-qdash" x1="20" y1="60" x2="220" y2="60"/><line class="md-qa md-qdash" x1="120" y1="8" x2="120" y2="112"/>
         <ellipse class="md-qe md-qe1" cx="120" cy="60" rx="96" ry="38" transform="rotate(-20 120 60)"/>
         <ellipse class="md-qe md-qe2" cx="120" cy="60" rx="62" ry="25" transform="rotate(-20 120 60)"/>
         <g transform="rotate(-20 120 60)"><ellipse class="md-qe md-qe3" cx="120" cy="60" rx="34" ry="14"/></g>
         <circle class="md-qtrue" cx="120" cy="60" r="3.5"/>
       </svg>
       <p class="md-q-t">How sure are the parameters?</p>
       <p class="md-q-d">Fit the unknown parameters to your data and see how precise each one is: confidence intervals, t-tests, correlations.</p>
       <span class="md-q-fn">parmest · uncert · estima</span>
     </a>
     <a class="md-q" href="ug_interactive.html#ia-sampling">
       <svg class="md-qart md-q-des" viewBox="0 0 240 120" aria-hidden="true">
         <line class="md-qa" x1="14" y1="80" x2="230" y2="80"/>
         <path class="md-qc md-qc1" d="M14,76 C60,74 90,30 140,22 C180,16 210,18 226,18"/>
         <circle class="md-qs" cx="40" cy="73" r="4"/><circle class="md-qs" cx="88" cy="46" r="4"/>
         <circle class="md-qs" cx="118" cy="27" r="4"/><circle class="md-qs" cx="168" cy="18" r="4"/><circle class="md-qs" cx="214" cy="18" r="4"/>
         <path class="md-qu" d="M14,112 H70 V96 H132 V106 H178 V92 H226"/>
       </svg>
       <p class="md-q-t">Which experiment next?</p>
       <p class="md-q-d">Inputs, switching times and sampling times chosen to shrink the uncertainty the most, with D, A, E, ME, ORB or SEM.</p>
       <span class="md-q-fn">mbdoe_pp · sensa</span>
     </a>
   </div>

   <div class="md-sec-head">
     <p class="md-eyebrow">How it reads</p>
     <p class="md-sec-title" role="heading" aria-level="2">One round in four lines</p>
     <p class="md-sec-sub">A study repeats this round until the parameters are precise enough or one model clearly wins.</p>
   </div>

   <div class="md-show">
     <div class="md-show-steps" role="tablist" aria-label="The four steps of a round">
       <button type="button" role="tab" class="md-on" data-i="0"><b>1</b><span>Fit<small>parmest</small></span><i></i></button>
       <button type="button" role="tab" data-i="1"><b>2</b><span>How sure?<small>uncert</small></span><i></i></button>
       <button type="button" role="tab" data-i="2"><b>3</b><span>Design<small>mbdoe_pp</small></span><i></i></button>
       <button type="button" role="tab" data-i="3"><b>4</b><span>Run<small>expera</small></span><i></i></button>
     </div>
     <div class="md-show-code">
       <div class="md-show-dots" aria-hidden="true"><span></span><span></span><span></span><span class="md-show-file">study.py</span></div>
       <pre><code><span class="md-ln md-on" data-i="0"><span class="md-v">est</span>    = <span class="md-f">parmest</span>(system, models, iden_opt)</span>
   <span class="md-ln" data-i="1"><span class="md-v">unc</span>    = <span class="md-f">uncert</span>(est, system, models, iden_opt)</span>
   <span class="md-ln" data-i="2"><span class="md-v">design</span> = <span class="md-f">mbdoe_pp</span>(des_opt, system, models, round=<span class="md-k">1</span>)</span>
   <span class="md-ln" data-i="3"><span class="md-f">expera</span>(system, models, insilicos, design, expr=<span class="md-k">3</span>)</span></code></pre>
       <p class="md-show-cap" aria-live="polite">Fit the unknown parameters to all the data so far: weighted least squares or maximum likelihood, with a choice of optimisers.</p>
     </div>
   </div>

   <section class="md-spot">
     <div class="md-spot-text">
       <p class="md-eyebrow md-eyebrow-110">New in <span class="md-ver md-ver-110">1.1</span></p>
       <p class="md-spot-title" role="heading" aria-level="2">Design for ill-conditioned systems</p>
       <p>When the Fisher matrix is nearly singular, D, A and E struggle. Two criteria from the ORB/SEM paper
         (Computers &amp; Chemical Engineering, 2026) never invert it: <b>ORB</b> lifts the weakest independent
         direction, <b>SEM</b> spreads the information evenly over all of them.</p>
       <div class="md-spot-links">
         <a href="ug_reference.html#pp-illcond">The theory</a>
         <a href="ug_interactive.html#ia-spectrum">See it at work</a>
         <a href="tutorials.html#tut-convrep">Tutorial 4d</a>
         <a href="tutorials.html#cs-illcond-paper">Case studies</a>
       </div>
     </div>
     <div class="md-spot-art" aria-hidden="true">
       <div class="md-bars">
         <i style="--a:1;--b:1"></i><i style="--a:.62;--b:.86"></i><i style="--a:.36;--b:.74"></i><i style="--a:.16;--b:.63"></i><i style="--a:.05;--b:.55"></i>
       </div>
       <div class="md-bars-l"><span>eigenvalues of the Fisher matrix</span><span class="md-bars-tag"><em>before</em><em>with ORB</em></span></div>
     </div>
   </section>

   <div class="md-sec-head">
     <p class="md-eyebrow">Where to go</p>
     <p class="md-sec-title" role="heading" aria-level="2">Start where you are</p>
   </div>

.. grid:: 1 1 2 4
   :gutter: 3
   :class-container: md-paths

   .. grid-item-card:: :octicon:`rocket;1.3em` Onboarding guide
      :link: user_guide
      :link-type: doc
      :class-card: md-card

      Install, run a first study, then set up your own. **Start here.**

   .. grid-item-card:: :octicon:`play;1.3em` Hands-on tutorials
      :link: tutorials
      :link-type: doc
      :class-card: md-card

      A tutorial per function and the case studies of two papers, in Google Colab.

   .. grid-item-card:: :octicon:`light-bulb;1.3em` Key ideas
      :link: concepts
      :link-type: doc
      :class-card: md-card

      The ideas behind MIDDoE, with interactive figures that show them at work.

   .. grid-item-card:: :octicon:`code;1.3em` API reference
      :link: api
      :link-type: doc
      :class-card: md-card

      The dozen functions you call, in workflow order, with every argument.

.. raw:: html

   <section class="md-band">
     <div>
       <p class="md-band-t">Run your first study in fifteen minutes.</p>
       <p class="md-band-s">Install, copy the getting-started script, and watch the parameters converge round by round.</p>
     </div>
     <div class="md-band-cta">
       <a class="md-cta md-cta-light" href="getting_started.html">Get started <span aria-hidden="true">→</span></a>
       <a class="md-cta md-cta-line" href="tutorials.html">Browse the notebooks</a>
     </div>
   </section>

.. toctree::
   :maxdepth: 2
   :hidden:

   user_guide
   concepts
   tutorials
   api
   changelog

Cite MIDDoE
-----------

MIDDoE implements the methods of the MIDDoE paper and goes beyond it, for example with the ORB and
SEM design criteria for ill-conditioned systems (:ref:`pp-illcond`), FIM spectral metrics and the
MBDoE Excel and text reports (see the :doc:`api`).
If you use it in your research, please cite:

.. tab-set::
   :class: md-cite

   .. tab-item:: :md-brand:`MIDDoE` :md-ver:`1.0`

      The package: model identification, discrimination and calibration.

      Tabrizi, Z., Barbera, E., Leal da Silva, W.R., & Bezzo, F. (2025). MIDDoE: An MBDoE Python
      package for model identification, discrimination, and calibration. *Digital Chemical
      Engineering*, 17, 100276. https://doi.org/10.1016/j.dche.2025.100276

   .. tab-item:: :md-brand:`MIDDoE` :md-ver110:`2.0`

      Design for ill-conditioned systems, the ORB and SEM criteria (please also cite the
      :md-brand:`MIDDoE` :md-ver:`1.0` paper):

      Tabrizi, Z., Leal da Silva, W.R., & Bezzo, F. (2026). Two novel criteria for model-based design
      of experiments in ill-conditioned systems. *Computers & Chemical Engineering*, 214, 109806.
      https://doi.org/10.1016/j.compchemeng.2026.109806

   .. tab-item:: :md-brand:`MIDDoE` applications

      Applied in, for example:

      Tabrizi, Z., Rodriguez, C., Barbera, E., Leal da Silva, W.R., & Bezzo, F. (2025). Wet
      carbonation of industrial recycled concrete fines: experimental study and reaction kinetic
      modeling. *Ind. Eng. Chem. Res.*, 64(45), 21412–21425. https://doi.org/10.1021/acs.iecr.5c02835

      Tabrizi, Z., Barbera, E., Leal da Silva, W.R., & Bezzo, F. (2026). A multiscale and multiphase
      ionic-state kinetic model for direct aqueous carbonation of cementitious materials. *ACS
      Sustainable Chem. Eng.* https://doi.org/10.1021/acssuschemeng.6c07731

      Bolourchian Tabrizi, S.Z. (2026). Optimisation of the experimental information for kinetic
      modelling of mineral carbonation reactions. Doctoral thesis, University of Padova.
      https://hdl.handle.net/11577/3602758

**Other** :md-brand:`MIDDoE` **sources:** Tabrizi, S.Z.B., Barbera, E., Da Silva, W.R.L., & Bezzo, F.
(2025). A Python/Numpy-based package to support model discrimination and identification. In J.F.M.
Van Impe et al. (Eds.), *Systems and Control Transactions*, 4, 1282–1287.
https://doi.org/10.69997/sct.192104

**Source code** on `GitHub <https://github.com/zuhairblr/middoe>`__ · **package** on
`PyPI <https://pypi.org/project/middoe/>`__ · **questions and bug reports** in the
`issue tracker <https://github.com/zuhairblr/middoe/issues>`__ · :ref:`genindex`
