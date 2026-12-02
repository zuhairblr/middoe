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
       <div class="md-logo" title="MIDDoE">
         <div class="md-logo-art"><svg class="md-logo-svg" viewBox="0 0 1016 671" role="img" aria-label="MIDDoE"><g class="md-lg-orbits"><g class="md-lg-o" data-c="564.5 230.3"><ellipse class="md-lg-orbit" cx="564.5" cy="230.3" rx="476" ry="53.7" transform="rotate(25 564.5 230.3)" stroke-width="19.8" pathLength="1"/></g><g class="md-lg-o" data-c="459 196.7"><ellipse class="md-lg-orbit" cx="459" cy="196.7" rx="305.9" ry="34.5" transform="rotate(-30 459 196.7)" stroke-width="15.7" pathLength="1"/></g><g class="md-lg-o" data-c="468.5 180.3"><ellipse class="md-lg-orbit" cx="468.5" cy="180.3" rx="120.7" ry="37.7" transform="rotate(85.1 468.5 180.3)" stroke-width="11.9" pathLength="1"/></g></g><g class="md-lg-eye" data-c="470.1 190.6"><ellipse class="md-lg-ring" cx="470.1" cy="190.6" rx="41.5" ry="19.8" transform="rotate(-45.5 470.1 190.6)" stroke-width="7.8" pathLength="1"/><g class="md-lg-pupil"><ellipse class="md-lg-inner" cx="474.5" cy="185.9" rx="24.6" ry="12.6" transform="rotate(-75 474.5 185.9)" stroke-width="3.9" pathLength="1"/><circle class="md-lg-dot" cx="474.5" cy="185.9" r="6.5"/></g></g><g class="md-lg-letters"><path class="md-lg-mid md-lg-l" d="M118.5,320.0 L155.5,320.0 L156.9,320.5 L209.4,548.5 L210.5,550.1 L332.2,320.5 L333.5,320.0 L376.5,320.0 L377.2,320.5 L377.2,660.5 L376.5,661.0 L333.5,661.0 L332.2,660.5 L332.0,403.5 L331.5,402.2 L194.5,660.5 L192.2,652.5 L134.5,401.1 L133.4,402.5 L50.5,660.2 L49.5,661.0 L6.5,661.0 L5.4,660.5 L117.1,321.5Z" fill-rule="evenodd"/><path class="md-lg-mid md-lg-l" d="M478.5,318.1 L528.5,318.2 L546.5,319.1 L565.5,321.1 L583.5,324.2 L602.5,329.1 L621.5,336.2 L636.5,343.2 L651.5,352.4 L668.5,365.9 L678.5,375.9 L689.0,388.5 L698.0,402.5 L704.9,416.5 L710.8,432.5 L714.9,449.5 L717.8,469.5 L718.8,488.5 L718.0,508.5 L715.9,525.5 L711.7,543.5 L707.7,556.5 L700.5,573.5 L692.5,587.5 L683.0,600.5 L677.8,606.5 L672.2,612.5 L659.5,623.9 L646.5,633.0 L632.5,640.8 L615.5,647.8 L598.5,652.7 L581.5,655.9 L565.5,657.8 L540.5,659.0 L430.5,659.0 L429.6,658.5ZM518.5,359.1 L482.0,617.5 L482.5,618.5 L522.5,618.5 L545.5,617.8 L568.5,615.7 L588.5,611.9 L598.5,608.9 L608.5,604.8 L619.3,598.5 L629.5,590.7 L638.7,581.5 L645.7,572.5 L653.8,559.5 L659.5,547.5 L663.9,534.5 L667.7,518.5 L668.7,510.5 L669.7,500.5 L669.9,482.5 L668.9,468.5 L666.9,455.5 L662.5,440.5 L658.7,431.5 L656.5,426.6 L649.1,414.5 L641.9,405.5 L636.5,400.0 L628.3,392.5 L617.5,384.3 L604.5,376.2 L592.5,370.5 L574.5,364.3 L565.5,362.1 L551.5,360.0 L534.5,359.0Z" fill-rule="evenodd"/><path class="md-lg-bar md-lg-l" d="M427.5,320.0 L473.5,320.0 L474.2,320.5 L473.8,324.5 L426.3,660.5 L425.5,661.0 L380.5,661.0 L379.6,660.5 L380.2,655.5 L427.0,320.5Z" fill-rule="evenodd"/><path class="md-lg-doe md-lg-l" d="M725.5,514.0 L746.5,514.0 L759.5,515.1 L773.5,518.2 L782.5,521.3 L793.5,527.4 L803.3,535.5 L810.7,544.5 L815.9,554.5 L819.7,567.5 L820.9,578.5 L820.6,591.5 L819.6,598.5 L816.8,609.5 L813.8,616.5 L810.9,621.5 L804.5,630.2 L800.2,634.5 L793.5,639.7 L781.5,645.9 L767.5,649.7 L758.5,650.8 L707.5,651.0 L705.4,650.5 L722.2,529.5 L724.4,515.5ZM741.5,531.1 L740.3,532.5 L739.3,539.5 L726.3,632.5 L727.5,633.9 L748.5,633.8 L764.5,632.1 L773.5,629.8 L782.5,625.0 L788.5,619.7 L793.9,612.5 L796.9,606.5 L799.7,598.5 L800.9,592.5 L801.2,578.5 L800.8,572.5 L799.8,567.5 L797.8,561.5 L792.6,552.5 L787.1,546.5 L778.5,540.0 L769.5,535.4 L759.5,532.4 L750.5,531.2Z" fill-rule="evenodd"/><path class="md-lg-doe md-lg-l" d="M865.5,556.4 L870.5,556.3 L875.5,557.0 L884.5,560.2 L891.3,565.5 L895.9,571.5 L898.8,577.5 L900.8,584.5 L901.9,594.5 L900.8,608.5 L898.8,617.5 L894.7,627.5 L889.7,635.5 L883.0,642.5 L875.5,647.7 L870.5,649.8 L861.5,651.4 L853.5,651.2 L844.5,648.7 L839.5,645.7 L833.2,639.5 L830.1,634.5 L827.1,626.5 L825.9,620.5 L825.9,601.5 L827.2,594.5 L829.2,587.5 L832.3,580.5 L839.1,570.5 L844.5,565.1 L851.5,560.3 L857.5,557.9ZM864.5,570.3 L860.5,572.0 L857.5,574.1 L854.0,577.5 L851.2,581.5 L847.1,589.5 L845.3,594.5 L843.1,605.5 L843.0,619.5 L845.1,627.5 L848.3,632.5 L850.5,634.9 L853.5,636.8 L856.5,637.8 L861.5,637.8 L864.5,636.9 L869.5,634.1 L873.5,630.2 L876.9,625.5 L879.6,620.5 L881.8,614.5 L883.7,606.5 L883.8,587.5 L882.7,582.5 L881.0,578.5 L878.5,574.8 L874.5,571.5 L870.5,570.1Z" fill-rule="evenodd"/><path class="md-lg-doe md-lg-l" d="M923.5,514.4 L925.5,514.0 L993.5,514.0 L995.4,514.5 L993.6,530.5 L992.5,531.1 L940.5,531.1 L939.5,531.2 L938.5,532.5 L933.0,572.5 L933.5,573.1 L935.5,573.1 L979.5,573.1 L980.5,573.5 L980.9,574.5 L979.0,589.5 L977.5,590.6 L931.5,590.5 L930.5,591.0 L929.2,596.5 L924.1,632.5 L924.5,633.5 L925.5,633.9 L994.5,633.9 L995.5,634.5 L993.3,649.5 L992.5,650.9 L905.5,651.0 L903.9,650.5 L907.3,624.5Z" fill-rule="evenodd"/></g></svg></div>
         <span class="md-ver md-ver-110 md-logo-ver" data-release aria-label="latest release"></span>
       </div>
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
