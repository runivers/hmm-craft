hmm-craft Changelog
===================

The changes of hmm-craft, a fork of hmmlearn, come first. The entries from
"Version 0.3.3" down are hmmlearn's own history, kept as written.

Unreleased
~~~~~~~~~~

- Changed: ``fit`` refuses an ``n_iter`` that is not a whole number of at least 0,
  naming it in the ``ValueError``.
- Fixed: ``fit`` keeps, logging a warning, a ``transmat_`` or ``CategoricalHMM`` ``emissionprob_``
  row whose update is all zeros, as its expected counts are; such fits change; see DIFFERENCES.md.
- Changed: fits are checked to equal the previous release's, not hmmlearn 0.3.3's, which stays a
  report until 1.0; a fit may change without an option, named here and in DIFFERENCES.md.
- Changed: ``utils.fill_covars`` raises ``ValueError`` for an unknown ``covariance_type``, as does
  ``covars_`` of a ``GaussianHMM`` or ``VariationalGaussianHMM`` set to one; both returned ``None``.
- Changed: ``fit`` names a parameter not finite if the next E-step raises; errors name a sequence of
  probability zero; ``fit`` raising before any M-step drops ``X``'s row totals; see DIFFERENCES.md.
- Changed: ``ValueError`` names an undocumented ``PoissonHMM``, ``GaussianHMM``, ``GMMHMM`` or
  variational prior, posterior, row off 1, infinite mean or covariance, ``PoissonHMM`` prior shape.
- Added: ``exceptions.NumericalError``, a ``ValueError`` raised on a numerical failure; ``fit`` sets
  ``stop_reason_`` (why EM stopped) and ``n_covars_regularized_``; predictions log such covariances.
- Documented: CITATION.cff gives the version and its release date; LICENSE.txt's third clause
  names hmmlearn and the runivers organization.
- Documented: CITATION.cff gives the Zenodo DOI and the maintainer's name; README.rst says how to
  cite.
- Documented: the hook that accumulates statistics under ``implementation="scaling"`` no longer
  says it is for ``"log"``; the summary of each docstring in the package is one line.
- Documented: which E-step the error of ``fit`` for a parameter not finite refers to; DIFFERENCES.md
  lists every private attribute held during ``fit``.
- Documented: the shapes of ``PoissonHMM`` priors and of a ``full`` or ``tied`` ``GMMHMM``
  ``covars_prior``; a ``GaussianHMM`` ``covars_weight`` may be an array of one element.

Version 0.6.0
~~~~~~~~~~~~~

Released on December 5, 2026.

- Fixed: ``fit`` keeps a ``GaussianHMM`` mean and covariance and a ``GMMHMM`` covariance whose
  update is 0 / 0 (no posterior mass), clips a negative ``GMMHMM`` weight at 0; see DIFFERENCES.md.
- Fixed: ``GMMHMM`` ``aic``/``bic`` change; with scipy 1.18, float16 and long double in float64's
  range: same results, no warning; a float64 ``MultinomialHMM`` row off 1 works; see DIFFERENCES.md.
- Fixed: variational models predict whatever ``params`` and ``n_iter`` say; ``covars_`` takes the
  matrices it returns; ``GMMHMM`` ``full``/``tied`` ``covars_`` in 8-byte long double work.
- Fixed: ``VariationalGaussianHMM`` ``full``, ``diag`` and ``spherical`` fits without ``"m"`` in
  ``params`` replace a covariance update no iteration can use; such fits change; see DIFFERENCES.md.
- Fixed: a model pickled or copied during ``fit`` no longer carries a training sequence or other
  values of the running E-step, nor does one loaded from such a pickle; its fits and scores change.
- Fixed: each Windows wheel carries a C++ runtime (``msvcp140.dll``) at least as new as the build
  tools of its modules, as Microsoft requires; the 0.5.0 wheels carry an older one.
- Fixed: with scipy 1.17, a ``MultinomialHMM`` row off 1 that reaches scipy as given brings scipy's
  ``FutureWarning`` as many times as with hmmlearn 0.3.3.
- Changed: ``fit`` raises ``ValueError`` naming an undocumented ``GaussianHMM`` prior or variational
  start or transition array, an asymmetric ``GMMHMM`` ``covars_prior`` or a kept infinite posterior.
- Changed: ``PoissonHMM`` fits with a non-zero ``lambdas_prior`` or ``lambdas_weight`` change, an
  array read per state; ``fit`` raises if a parameter ends NaN or infinite; see DIFFERENCES.md.
- Changed: a ``GMMHMM`` start whose k-means gives a state fewer samples than ``n_mix`` draws its
  means from ``random_state`` when set, not numpy's global generator; such fits change.
- Changed: the ``docs`` extra needs Sphinx 8.2 or newer, which its theme requires.
- Changed: ``GMMHMM.fit`` with ``full`` or ``tied`` covariances factors each covariance once per
  E-step, not at every sequence; same results in DIFFERENCES.md's check.
- Changed: ``fit`` writes no parameter but ``n_features``; ``n_iter``/``tol``/``verbose`` set later
  replace its monitor's, not an assigned one: such fits change; unequal spherical ``covars_`` raise.
- Changed: ``decode``/``predict``/``predict_proba``/``score_samples`` log a sequence of probability
  zero (results unchanged); ``"scaling"``'s error says so; MAP ``decode`` logs its fallback once.
- Changed: ``n_threads`` is an upper bound: ``fit`` uses no more threads than the processor count
  Python reports, so a larger value no longer costs memory; same fits in DIFFERENCES.md's check.
- Added: ``kmeans_params`` on ``GaussianHMM``, ``GMMHMM``, ``VariationalGaussianHMM``: options for
  their k-means start; options other than its defaults change the fit; ``None`` or ``{}`` keep it.
- Added: ``filtered`` on ``predict_proba``: ``True`` gives the state probabilities given the samples
  up to each sample only (filtering), not the whole sequence; the default, ``False``, is unchanged.
- Added: Python 3.11 is supported, with CPython 3.11 wheels for Linux (x86_64, aarch64), macOS
  (arm64, x86_64) and Windows; the minimum numpy, scipy and scikit-learn versions do not change.
- Documented: the update ``PoissonHMM``'s ``lambdas_prior`` and ``lambdas_weight`` give; ``None``,
  which raised, is no longer offered.

Version 0.5.0
~~~~~~~~~~~~~

Released on November 18, 2026.

- Fixed: tests of the variational models no longer fail for some random seeds.
- Fixed: mistakes in parameters and ``X`` raise a ``ValueError`` naming them; ``MultinomialHMM``
  starts a missing ``emissionprob_``; prediction no longer modifies a non-variational model.
- Fixed: ``implementation="scaling"`` computes a sequence that underflows with the log functions
  instead of raising, unless they give no finite log-likelihood for it, which raises as before.
- Fixed: a refused ``fit`` no longer makes the next one fail; ``n_features=None`` fits as unset; a
  kept ``emissionprob_`` counts the symbols; prediction no longer modifies a variational model.
- Changed: ``ValueError``, not a result, for invalid parameters or ``X`` and for ``sample(0)``; the
  non-variational models convert parameters to arrays when assigned; no ``MultinomialHMM`` warning.
- Changed: the variational models refuse invalid parameters by name and convert them to arrays when
  assigned (see DIFFERENCES.md); the other models check parameters with fewer numpy and scipy calls.
- Changed: Gaussian emissions use C++ loops, Poisson and multinomial ones fewer scipy calls, and
  ``GMMHMM`` computes its mixture densities once per E-step; same results in DIFFERENCES.md's check.
- Changed: the k-means start runs on one thread, so a seeded fit at two or more threads changes: it
  now gives the one-thread result; see DIFFERENCES.md. Requires ``threadpoolctl`` 3.5.0 or newer.
- Changed: ``fit`` computes each E-step for blocks of sequences, not one sequence at a time; a
  subclass replacing an E-step method keeps the old loop; same results in DIFFERENCES.md's check.
- Changed: ``GaussianHMM.fit`` with ``full`` or ``tied`` covariances factors each covariance once
  per E-step, not once per sequence; same results in DIFFERENCES.md's check.
- Added: ``n_threads`` for every model: ``fit`` computes the passes and transition counts of several
  sequences on that many threads; default 1, as before; same fits in DIFFERENCES.md's check.
- Documented: the shapes ``GMMHMM`` accepts for its priors, per covariance type; when
  ``ConvergenceMonitor.converged`` is true.

Version 0.4.1
~~~~~~~~~~~~~

Released on November 16, 2026.

- Fixed: a ``GaussianHMM`` test with priors no longer fails for some random seeds.
- Changed: ``full`` and ``tied`` fits with numpy older than 2.0.2 and AVX-512 no longer depend on
  memory placement; their last bits can differ from 0.3.3's; see DIFFERENCES.md.
- Documented: the shapes ``GaussianHMM`` accepts for its mean and covariance priors, per
  covariance type; the docstring gave a shape that raises or acts on features.
- Documented: ``decode``, ``predict``, ``predict_proba`` and ``score_samples`` use the later samples
  of each sequence; the tutorial shows the state probabilities given the samples so far.
- Documented: docstring examples run as written and are now tested; corrected the default
  ``covariance_type``, what ``ConvergenceMonitor.history`` holds and the summary of ``decode``.

Version 0.4.0
~~~~~~~~~~~~~

Released on November 15, 2026.

- Forked from hmmlearn 0.3.3. The package is now ``hmmcraft``, the distribution ``hmm-craft``.
- Requires Python 3.12, numpy 1.26.0, scipy 1.11.2 and scikit-learn 1.3.1, or newer.
- Wheels for CPython 3.12 to 3.15 on Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows.
- Fixed: spherical ``GaussianHMM`` ``covars_`` shape, ``sample()`` variances (Moussa Ouallaf); MAP
  ``decode`` log-probability; ``normalize`` on axis 0 (ktz03); no shape set; ``lengths`` (AryanRG).
- Changed: ``GaussianHMM`` with ``"c"`` but not ``"m"`` in ``params`` now fits, which changes those
  fits; see DIFFERENCES.md (Matthew Danielson).
- Added: ``state_occupancy_`` after ``fit``; ``GaussianHMM(covars_floor=)``, off by default, floors
  covariances after each M-step and changes fits then (Moussa Ouallaf).
- Documented: the package's architecture in ARCHITECTURE.md; version numbers (first release
  0.4.0), deprecations and supported versions in RELEASING.md; CITATION.cff.
- Corrected: an earlier commit message overstated how closely one intermediate commit matched 0.3.3;
  see DIFFERENCES.md.

Version 0.3.3
~~~~~~~~~~~~~

Released on October 31, 2024.

- Provide wheels compatible with numpy 2.

Version 0.3.2
-------------

Released on March 1st, 2024.

- update CI/CD Pipelines that were troublesome

Version 0.3.1
-------------

Released on March 1st, 2024.

- Support Python 3.8-3.12
- Improve stability of test suite.  Ensure the documentation examples are covered.
- Documentation Improvements throughout.

Version 0.3.0
-------------

Released on April 18th, 2023.

- Introduce learning HMMs with Variational Inference.  Support
  Gaussian and Categorical Emissions.  This feature is provisional and subject
  to further changes.
- Deprecated support for inputs of shape other than ``(n_samples, 1)`` for
  categorical HMMs.
- Removed the deprecated ``iter_from_X_lengths`` and ``log_mask_zero``;
  ``lengths`` arrays that do not sum up to the entire array length are no
  longer supported.
- Support variable ``n_trials`` in ``MultinomialHMM``, except for sampling.

Version 0.2.8
-------------

Released on September 26th, 2022.

- The ``PoissonHMM`` class was added with an example use case.
- For ``MultinomialHMM``, parameters after ``transmat_prior`` are now
  keyword-only.
- ``startmat_`` and ``transmat_`` will both be initialized with random
  variables drawn from a Dirichlet distribution, to maintain the old
  behavior, these must be initialized as ``1 / n_components``.
- The old ``MultinomialHMM`` class was renamed to ``CategoricalHMM`` (as that's
  what it actually implements), and a new ``MultinomialHMM`` class was
  introduced (with a warning) that actually implements a multinomial
  distribution.
- ``hmmlearn.utils.log_mask_zero`` has been deprecated.

Version 0.2.7
-------------

Released on February 10th, 2022.

- Dropped support for Py3.5 (due to the absence of manylinux wheel supporting
  both Py3.5 and Py3.10).
- ``_BaseHMM`` has been promoted to public API and has been renamed to
  ``BaseHMM``.
- MultinomialHMM no longer overwrites preset ``n_features``.
- An implementation of the Forward-Backward algorithm based upon scaling
  is available by specifying ``implementation="scaling"`` when instantiating
  HMMs. In general, the scaling algorithm is more efficient than an
  implementation based upon logarithms. See `scripts/benchmark.py` for
  a comparison of the performance of the two implementations.
- The *logprob* parameter to `.ConvergenceMonitor.report` has been renamed to
  *log_prob*.

Version 0.2.6
-------------

Released on July 18th, 2021.

- Fixed support for multi-sequence GMM-HMM fit.
- Deprecated ``utils.iter_from_X_lengths``.
- Previously, APIs taking a *lengths* parameter would silently drop the last
  samples if the total length was less than the number of samples.  This
  behavior is deprecated and will raise an exception in the future.

Version 0.2.5
-------------

Released on February 3rd, 2021.

- Fixed typo in implementation of covariance maximization for GMMHMM.
- Changed history of ConvergenceMonitor to include the whole history for
  evaluation purposes.  It can no longer be assumed that it has a maximum
  length of two.

Version 0.2.4
-------------

Released on September 12th, 2020.

.. warning::
   GMMHMM covariance maximization was incorrect in this release.  This bug was
   fixed in the following release.

- Bumped previously incorrect dependency bound on scipy to 0.19.
- Bug fix for 'params' argument usage in GMMHMM.
- Warn when an explicitly set attribute would be overridden by
  ``init_params_``.

Version 0.2.3
-------------

Released on December 17th, 2019.

Fitting of degenerate GMMHMMs appears to fail in certain cases on macOS; help
with troubleshooting would be welcome.

- Dropped support for Py2.7, Py3.4.
- Log warning if not enough data is passed to fit() for a meaningful fit.
- Better handle degenerate fits.
- Allow missing observations in input multinomial data.
- Avoid repeatedly rechecking validity of Gaussian covariance matrices.

Version 0.2.2
-------------

Released on May 5th, 2019.

This version was cut in particular in order to clear up the confusion between
the "real" v0.2.1 and the pseudo-0.2.1 that were previously released by various
third-party packagers.

- Custom ConvergenceMonitors subclasses can be used (#218).
- MultinomialHMM now accepts unsigned symbols (#258).
- The ``get_stationary_distribution`` returns the stationary distribution of
  the transition matrix (i.e., the rescaled left-eigenvector of the transition
  matrix that is associated with the eigenvalue 1) (#141).

Version 0.2.1
-------------

Released on October 17th, 2018.

- GMMHMM was fully rewritten (#107).
- Fixed underflow when dealing with logs. Thanks to @aubreyli. See
  PR #105 on GitHub.
- Reduced worst-case memory consumption of the M-step from O(S^2 T)
  to O(S T). See issue #313 on GitHub.
- Dropped support for Python 2.6. It is no longer supported by
  scikit-learn.

Version 0.2.0
-------------

Released on March 1st, 2016.

The release contains a known bug: fitting ``GMMHMM`` with covariance
types other than ``"diag"`` does not work. This is going to be fixed
in the following version. See issue #78 on GitHub for details.

- Removed deprecated re-exports from ``hmmlean.hmm``.
- Speed up forward-backward algorithms and Viterbi decoding by using Cython
  typed memoryviews. Thanks to @cfarrow. See PR#82 on GitHub.
- Changed the API to accept multiple sequences via a single feature matrix
  ``X`` and an array of sequence ``lengths``. This allowed to use the HMMs
  as part of scikit-learn ``Pipeline``. The idea was shamelessly plugged
  from ``seqlearn`` package by @larsmans. See issue #29 on GitHub.
- Removed ``params`` and ``init_params`` from internal methods. Accepting
  these as arguments was redundant and confusing, because both available
  as instance attributes.
- Implemented ``ConvergenceMonitor``, a class for convergence diagnostics.
  The idea is due to @mvictor212.
- Added support for non-fully connected architectures, e.g. left-right HMMs.
  Thanks to @matthiasplappert. See issue #33 and PR #38 on GitHub.
- Fixed normalization of emission probabilities in ``MultinomialHMM``, see
  issue #19 on GitHub.
- ``GaussianHMM`` is now initialized from all observations, see issue #1 on GitHub.
- Changed the models to do input validation lazily as suggested by the
  scikit-learn guidelines.
- Added ``min_covar`` parameter for controlling overfitting of ``GaussianHMM``,
  see issue #2 on GitHub.
- Accelerated M-step fro `GaussianHMM` with full and tied covariances. See
  PR #97 on GitHub. Thanks to @anntzer.
- Fixed M-step for ``GMMHMM``, which incorrectly expected ``GMM.score_samples``
  to return log-probabilities. See PR #4 on GitHub for discussion. Thanks to
  @mvictor212 and @michcio1234.

Version 0.1.1
-------------

Initial release, released on February 9th 2015.
