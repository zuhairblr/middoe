.. _user-guide:

################
Onboarding guide
################

From installation to your own study, in six steps. Take them in order; each page ends with a button
to the next one.

.. grid:: 1
   :gutter: 2
   :class-container: md-path

   .. grid-item-card:: 1 · Get started
      :link: getting_started
      :link-type: doc
      :class-card: md-card md-step

      Install, then run a complete study in 15 minutes.

   .. grid-item-card:: 2 · Set up
      :link: ug_setup
      :link-type: doc
      :class-card: md-card md-step

      Your model file, the dictionaries, your data, the rounds.

   .. grid-item-card:: 3 · Settings
      :link: ug_settings
      :link-type: doc
      :class-card: md-card md-step

      The five choices that matter, and what to pick.

   .. grid-item-card:: 4 · Build your study
      :link: ug_builder
      :link-type: doc
      :class-card: md-card md-step

      Every dictionary and a run.py, with advice from your design space, constraints, parameters
      and model.

   .. grid-item-card:: 5 · Results
      :link: ug_results
      :link-type: doc
      :class-card: md-card md-step

      Is the model good enough? Where every file is.

   .. grid-item-card:: 6 · Reference
      :link: ug_reference
      :link-type: doc
      :class-card: md-card md-step

      Every key of every dictionary, when you need it.

One round of a study
====================

Everything in MIDDoE happens in **rounds**: each round adds an experiment and refits the model, until
the parameters are precise enough. Press play to watch three rounds, or click a step to see what it
does, the function you call and the idea behind it.

.. raw:: html

   <div class="mdw" data-widget="loop"></div>

.. button-ref:: getting_started
   :ref-type: doc
   :color: primary
   :shadow:
   :class: md-next

   Start with step 1: get started  →

When you want more examples
===========================

The :doc:`tutorials` go further than this guide: a tutorial for every function (estimation,
sensitivity, estimability, design, validation) and the case studies of the paper, each runnable in
the browser.

.. toctree::
   :hidden:

   getting_started
   ug_setup
   ug_settings
   ug_builder
   ug_results
   ug_reference
