hmm-craft
=========

hmm-craft is a fork of hmmlearn_, a set of algorithms for **unsupervised**
learning and inference of Hidden Markov Models. It is an independent project
and is not endorsed by the hmmlearn maintainers. The licence and the list of
authors are hmmlearn's, kept, with a line for this fork added.

.. _hmmlearn: https://github.com/hmmlearn/hmmlearn

For supervised learning of HMMs and similar models see seqlearn_.

.. _seqlearn: https://github.com/larsmans/seqlearn

The names
=========

The distribution is ``hmm-craft``. The package you import is ``hmmcraft``::

    pip install hmm-craft

and in Python::

    from hmmcraft import hmm

``pip install hmmcraft`` finds nothing: the hyphen belongs to the
distribution name only.

hmm-craft and hmmlearn share no file, so both can be installed in one
environment and imported in one process. A package that requires hmmlearn by
name keeps using hmmlearn.

To move code over from hmmlearn, change the import. ``from hmmlearn import
hmm`` becomes ``from hmmcraft import hmm``.

Stored models
=============

A file pickled or dumped with joblib by hmmlearn records module paths that
begin with ``hmmlearn.``. It does not load under hmm-craft: Python raises
``ModuleNotFoundError``. Loading it needs a mapping from ``hmmlearn.*`` to
``hmmcraft.*`` for the length of the load, and hmm-craft does not ship one.

A file saved with hmm-craft records ``hmmcraft.*`` and does not load in an
environment that has only hmmlearn.

What differs from hmmlearn 0.3.3
================================

* The package and distribution names above.
* The supported versions: Python 3.11 or newer, NumPy 1.26.0, SciPy 1.11.2,
  scikit-learn 1.3.1 and threadpoolctl 3.5.0, or newer. hmmlearn 0.3.3
  declares older minimums (NumPy 1.10, SciPy 0.19, scikit-learn 0.16) that
  cannot be installed on any Python it supports.
* The covariances of a spherical ``GaussianHMM``: ``covars_`` has one matrix
  per state, as documented, and ``sample()`` draws each state with its own
  variance.
* ``decode(algorithm="map")`` returns the sum of the log of the posterior
  probability of each chosen state, not the sum of the probabilities.
* ``state_occupancy_``: after ``fit``, the expected number of samples in each
  state, for every model.
* ``stop_reason_``: after ``fit``, why its iterations ended (tolerance,
  iteration cap, a decrease, or the monitor's own rule).
* ``n_covars_regularized_``: after ``fit`` of a ``GaussianHMM`` or ``GMMHMM``,
  how many times a covariance matrix could be factored only with ``1e-7``
  added to its diagonal; the predictions log it.
* ``GaussianHMM(covars_floor=...)``: a floor on the covariances after every
  M-step. The default, ``None``, applies none and gives hmmlearn 0.3.3's fit.
* ``n_threads``: every model's ``fit`` can compute the sequences of each
  E-step on several threads, one sequence per thread at a time, and no more
  threads than the processors the process may use, as Python reports them.
  ``DIFFERENCES.md`` names the data and versions on which two and four
  threads give the fits of one.
  The default, 1, starts no thread.
* ``kmeans_params``: options for the scikit-learn ``KMeans`` that starts
  ``GaussianHMM``, ``GMMHMM`` and ``VariationalGaussianHMM``, such as
  ``n_init`` or ``max_iter``. The default, ``None``, gives hmmlearn 0.3.3's
  start.
* A ``GaussianHMM`` that updates covariances but not means (``params``
  containing ``"c"`` without ``"m"``) now estimates its covariances. What
  hmmlearn 0.3.3 returned there was not an estimate, or raised; the exact
  result, for the default priors, is in ``DIFFERENCES.md``.
* The ``full`` and ``tied`` Gaussian log-densities no longer depend on where
  memory is placed. With NumPy before 2.0.2 on a CPU with AVX-512, hmmlearn
  0.3.3's last bits there could depend on it; this package's can differ from
  them. ``DIFFERENCES.md`` gives the details, and which of them were observed.
* The k-means that starts a fit runs on one thread. It starts the means of
  ``GaussianHMM`` and ``GMMHMM`` and the posterior parameters of
  ``VariationalGaussianHMM``. With two or more threads, hmmlearn 0.3.3's
  start for a fixed ``random_state`` can depend on the number of threads and
  on the order in which they finish; this package gives the one-thread
  start, so a fit from it can differ from hmmlearn 0.3.3's. ``DIFFERENCES.md``
  names the thread pools this covers and the test that compares the starts,
  with its data, versions and thread counts.
* Where the k-means of a ``GMMHMM`` start gives a state fewer samples than
  ``n_mix``, that state's means are drawn from ``random_state``; hmmlearn
  0.3.3 drew them from NumPy's global generator, so a fixed ``random_state``
  did not fix the start, and such fits change. With ``random_state=None``,
  the default, the draw is hmmlearn 0.3.3's.
* A ``PoissonHMM`` with a non-zero ``lambdas_prior`` or ``lambdas_weight``
  updates the rates of each state from that state's own expected number of
  samples. hmmlearn 0.3.3 weighed the prior against the number of all
  samples in every state, so those fits change. A prior given as an array
  of ``n_components`` entries, the documented shape, holds one entry per
  state; hmmlearn 0.3.3 read it along the features. With both at zero, the
  default, the update is hmmlearn 0.3.3's expression. ``DIFFERENCES.md``
  gives both expressions.
* A ``GaussianHMM`` state that gets no posterior mass in an iteration of
  ``fit`` keeps its mean and covariance. hmmlearn 0.3.3 divided zero by zero
  there, and the fit ended with NaN parameters or raised. ``DIFFERENCES.md``
  gives the exact condition.
* A ``GMMHMM`` covariance whose update divides zero by zero keeps its value:
  with the default priors, that of a mixture component that gets no posterior
  mass in an iteration of ``fit``. hmmlearn 0.3.3 performed the division, and
  the fit ended with NaN parameters or raised. The component's mean is
  updated as before, and its weight too, apart from the clip of the next
  item. ``DIFFERENCES.md`` gives the condition for each covariance type.
* With a ``weights_prior`` below 1, the ``GMMHMM`` weight update can give a
  state a negative weight. Each component of that state whose numerator in
  the update is negative then gets weight 0, and the others are divided by
  their sum, as the start and transition updates do; hmmlearn 0.3.3 returned
  the negative weight, or NaN parameters when ``fit`` went on, or raised.
  ``DIFFERENCES.md`` gives the condition and the rows left as they were.
* A ``transmat_`` row that the M-step would set to zeros because no expected
  transition leaves its state keeps the values it had before that M-step,
  and so does a ``CategoricalHMM`` ``emissionprob_`` row that it would set
  to zeros because its state gets no posterior mass; ``fit`` logs a warning
  naming the states. hmmlearn 0.3.3, and hmm-craft up to 0.6.0, set such a
  row to zeros, which every prediction refuses. ``DIFFERENCES.md`` gives the
  condition.
* A ``VariationalGaussianHMM`` that updates covariances but not means
  (``params`` containing ``"c"`` without ``"m"``) keeps ``means_posterior_``
  and ``beta_posterior_``, as hmmlearn 0.3.3 does. When the scale that 0.3.3's
  expression gives a state is unusable (a ``full`` matrix with no inverse or a
  negative determinant; a ``diag`` or ``spherical`` scale with a zero entry or
  an odd count of negative ones), every state gets a scale computed about its
  kept mean instead. hmmlearn 0.3.3 stored it: a ``full`` fit returned
  covariances that every prediction refuses, and a ``diag`` or ``spherical``
  fit variances that are not positive; a fit that went on could return NaN
  parameters. ``DIFFERENCES.md`` gives the condition.
* ``fit`` raises ``NumericalError``, a ``ValueError``, when a parameter that
  its last M-step updated holds NaN or an infinity, naming the parameter and
  the iteration; hmmlearn 0.3.3 returned the model with it. No fitted value
  changes: a fit whose parameters are finite after its last M-step returns
  as before, whatever its earlier iterations. ``DIFFERENCES.md`` gives the
  cases.
* ``normalize(a, axis=0)`` gives zeros, not NaN, for a slice that sums to
  zero.
* ``lengths`` must be a one-dimensional array of positive integers; anything
  else raises ``ValueError``, including a two-dimensional array and a single
  integer, which hmmlearn 0.3.3 accepted. hmmlearn 0.3.3 also accepted zero
  and negative entries when the total matched; a zero entry, and some negative
  ones, gave its kernel a sequence without samples, and it then indexed outside
  its arrays.

``DIFFERENCES.md`` lists every difference except the names and the supported
versions.

Up to 0.6.0, apart from the differences above, the fits of this package were
checked to equal hmmlearn 0.3.3's to the bit, on the synthetic data, with the
versions, the seeds and the single thread given in the result table of
``DIFFERENCES.md``. 0.6.0 is the last release held to hmmlearn 0.3.3. After
0.6.0, each release is checked to equal the release before it to the bit, on
the same data and seeds with one thread, and every difference from it is named
in ``CHANGES.rst`` and ``DIFFERENCES.md``. Nothing is claimed beyond these
checks. Until 1.0 the comparison with hmmlearn 0.3.3 still runs beside that
check, as a report that does not block a change. ``DIFFERENCES.md`` describes
both comparisons. ``CHANGES.rst`` lists every change that a user of the package
sees.

Installation
============

Requires Python 3.11 or newer and, to build from source, a C++ compiler.
Python 3.9 and 3.10, past their end of life, are not supported; hmmlearn
0.3.3, which requires Python 3.8 or newer, installs on them.

To install from a checkout of this repository::

    pip install .

The tutorial, the API reference and the examples are in ``doc/`` and
``examples/``. There is no hosted documentation site.
``ARCHITECTURE.md`` describes how the package is built, from the Python API
to the C++ kernel.

Maintenance
===========

This fork has one maintainer and exists first for that maintainer's own use. It
is published so that others can install the same fixes. Issues and pull
requests are read as time allows; there is no response time. A bug with a short
example that runs as posted is looked at first. A feature request without a
pull request may be closed. Questions about using hidden Markov models are not
answered here.

If maintenance stops, the repository is archived on GitHub and the README
says so. The published releases stay on PyPI, and the ``hmm-craft`` name there
is not handed to anyone the maintainer does not know.

See ``CONTRIBUTING.md`` before opening an issue or a pull request,
``SECURITY.md`` to report a security problem, and ``CODE_OF_CONDUCT.md`` for
the rules of the project's spaces.

Citing
======

``CITATION.cff`` holds the citation metadata; GitHub shows it under "Cite this
repository". Each release is archived on Zenodo under the DOI
`10.5281/zenodo.24984890 <https://doi.org/10.5281/zenodo.24984890>`_, which
names all versions and resolves to the newest.

Licence
=======

BSD 3-Clause, see ``LICENSE.txt``. Copyright belongs to the hmmlearn authors
and contributors and, for the changes made here, to the hmm-craft authors and
contributors, both listed in ``AUTHORS.rst``.
