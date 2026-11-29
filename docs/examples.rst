Worked examples
===============

Read the fits, figures and numerical checks from the executed notebooks in this
documentation version, or download a notebook to reproduce them. Each empirical
notebook fetches its published data when run. The simulation generates its
panel. See :doc:`replication` for the software and data required for each study.

Empirical studies
-----------------

.. list-table::
   :header-rows: 1
   :widths: 28 57 15

   * - Read the notebook
     - Research question
     - Download
   * - `California tobacco control <notebooks/california.html>`__
     - How much did cigarette sales change after Proposition 99, and how sensitive is its placebo rank to unequal assignment?
     - :download:`.ipynb <../empirical_examples/california.ipynb>`
   * - `Conflict in the Basque Country <notebooks/basque.html>`__
     - How closely can the donor regions reproduce the Basque GDP path before the conflict?
     - :download:`.ipynb <../empirical_examples/basque.ipynb>`
   * - `German reunification <notebooks/germany.html>`__
     - How do GDP estimates change across the historical predictor specification and the common-sample comparisons?
     - :download:`.ipynb <../empirical_examples/germany.ipynb>`
   * - `Kansas tax cuts <notebooks/kansas.html>`__
     - How well do ridge augmentation and alternative specifications reproduce the published quarterly effects?
     - :download:`.ipynb <../empirical_examples/kansas.ipynb>`
   * - `Rhode Island decriminalization <notebooks/rhode_island.html>`__
     - Which annual effects on female gonorrhea incidence are compatible with the conformal tests?
     - :download:`.ipynb <../empirical_examples/rhode_island.ipynb>`

Simulation
----------

`When the closest donors share the policy <notebooks/donor_spillovers.html>`__
examines donor spillovers across 200 economies with a known treatment effect.
Compare estimation error and the frequency of rejecting the true effect path
for the full donor pool and for a prespecified distant-only pool.
:download:`Download the notebook <../simulated_examples/donor_spillovers.ipynb>`.
