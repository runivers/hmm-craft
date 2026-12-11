# How hmm-craft is built

This file describes the package from the Python API down to the C++ kernel,
what the package promises about its fits, and how a change to a fit is made.
It is written from the code in this repository; the code wins where the two
disagree.

## Layout

| Path | Holds |
|---|---|
| `src/hmmcraft/base.py` | `ConvergenceMonitor`, `_AbstractHMM` (the public methods and the fit loop), `BaseHMM` (expectation-maximization), `VariationalBaseHMM` (variational inference) |
| `src/hmmcraft/_emissions.py` | one base class per emission family: how to compute the emission probabilities, collect the statistics an M-step needs, and draw a sample |
| `src/hmmcraft/hmm.py` | the five EM models: `CategoricalHMM`, `GaussianHMM`, `GMMHMM`, `MultinomialHMM`, `PoissonHMM` |
| `src/hmmcraft/vhmm.py` | the two variational models: `VariationalCategoricalHMM`, `VariationalGaussianHMM` |
| `src/hmmcraft/utils.py` | public helpers: `normalize`, `log_normalize`, `fill_covars` |
| `src/hmmcraft/stats.py` | `log_multivariate_normal_density` for the four covariance types |
| `src/hmmcraft/exceptions.py` | `NumericalError`, the `ValueError` of a numerical failure |
| `src/hmmcraft/_utils.py`, `_kl_divergence.py` | private helpers; the KL divergences of the variational lower bound |
| `ext/_hmmc.cpp` | the C++ kernel, built by `setup.py` with pybind11 as `hmmcraft._hmmc` |
| `ext/_emissionsc.cpp` | emission loops in C++, built by `setup.py` with pybind11 as `hmmcraft._emissionsc` |
| `src/hmmcraft/tests/` | the suite, installed with the package |
| `scripts/` | the bit-equality check and the CI helpers; not installed |

## Classes

```mermaid
classDiagram
    BaseEstimator <|-- _AbstractHMM
    _AbstractHMM <|-- BaseHMM
    _AbstractHMM <|-- VariationalBaseHMM
    _AbstractHMM <|-- BaseCategoricalHMM
    _AbstractHMM <|-- BaseGaussianHMM
    BaseHMM <|-- BaseGMMHMM
    BaseHMM <|-- BaseMultinomialHMM
    BaseHMM <|-- BasePoissonHMM
    BaseCategoricalHMM <|-- CategoricalHMM
    BaseHMM <|-- CategoricalHMM
    BaseGaussianHMM <|-- GaussianHMM
    BaseHMM <|-- GaussianHMM
    BaseGMMHMM <|-- GMMHMM
    BaseMultinomialHMM <|-- MultinomialHMM
    BasePoissonHMM <|-- PoissonHMM
    BaseCategoricalHMM <|-- VariationalCategoricalHMM
    VariationalBaseHMM <|-- VariationalCategoricalHMM
    BaseGaussianHMM <|-- VariationalGaussianHMM
    VariationalBaseHMM <|-- VariationalGaussianHMM
```

`BaseEstimator` is scikit-learn's: it gives `get_params`, `set_params` and
cloning. A public model combines two halves. The emission half (a class of
`_emissions.py`) knows the distribution of one observation in one state. The
learning half (`BaseHMM` or `VariationalBaseHMM`) knows how the start
probabilities and the transition matrix are estimated. Categorical and
Gaussian emissions exist in both halves, so their emission classes derive
from `_AbstractHMM` and are combined with a learning class; the other three
emission classes derive from `BaseHMM` directly.

## The fit loop

`_AbstractHMM.fit(X, lengths)` is the only fit loop. `X` holds every
sequence, one after another; `lengths` gives the length of each, a positive
integer. `fit` first refuses an `n_components` less than 1, then passes `X`
and `lengths` to `_utils.split_X_lengths`, which raises `ValueError` for any
other entry and for a total that is not the number of samples, so no start is
computed from invalid `lengths`. It then removes the `state_occupancy_`,
`stop_reason_` and `n_covars_regularized_` an earlier fit left: a fit that
runs no iteration sets no `state_occupancy_`, and a fit that raises sets no
`stop_reason_` and no `n_covars_regularized_`. After
`_init`, `_check` and `_store_checked`, and before the first E-step, `_check_X`
checks `X` against the model. If one
of these four raises, or anything after them before the first M-step (the
monitor, `_set_missing_estimates`, the first E-step), `fit` puts back what its
start derived from `X`, as the class lists it in `_derived_from_X`:
`n_features`, unless `_n_features_from_emissions` gives the number it set; for
`GMMHMM` also the priors broadcast for the fit (`_broadcast_priors`); for
`MultinomialHMM` the row totals of `X` it holds when built with
`n_trials=None`. The categorical models list nothing. Then the error
propagates.

Once the start and `_check_X` have passed, `fit` gives the monitor the
constructor built (`_own_monitor`) the model's `n_iter`, `tol` and `verbose`;
a monitor assigned to `monitor_` is used as it is.

Then, before the first iteration, `fit` calls `_set_missing_estimates` in
numpy's error state `all="ignore"`. The variational models set there the
point estimates a prediction reads that are not set and that no M-step of the
call will set, those whose letter is not in `params` and, when no iteration
runs, all of them: `startprob_`, `transmat_`, `emissionprob_` and the stored
covariances, by the functions their M-steps call (`_over_total`,
`_over_row_totals`, `_scale_over_dof`). The other models set nothing there:
`_init` starts each of their parameters.

```mermaid
flowchart TD
    A["fit(X, lengths)"] --> B["_init: starting parameters<br/>(named in init_params, or not yet set)"]
    B --> C["_check: shapes and values"]
    C --> S["_store_checked: what the checked parameters imply"]
    S --> X["_check_X: X against the model"]
    X --> M["_set_missing_estimates: estimates<br/>no M-step of this fit sets"]
    M --> D["_do_estep"]
    D --> E["_compute_lower_bound"]
    E --> F["_do_mstep: new parameters<br/>(those named in params)"]
    F --> R["_non_finite_mstep_value: the first<br/>value not finite, or None"]
    R --> G{"ConvergenceMonitor:<br/>n_iter reached, or gain below tol?"}
    G -- no --> D
    G -- yes --> N{"a value of the last<br/>M-step not finite?"}
    N -- no --> H["stop_reason_, n_covars_regularized_,<br/>return self"]
    N -- yes --> V["raise NumericalError"]
    D -- "ValueError after a value not finite" --> V
```

After each M-step, `fit` reads the values that M-step wrote, as the class
lists them in `_mstep_values`: pairs of a letter of `params` and the
attribute that update assigns, in the order the M-step computes them. Only
those whose letter is in `params` are read, and an attribute the M-step never
assigned is skipped. The test is the comparison `_check_finite` makes, so it
sets no floating-point flag. Nothing is raised inside the loop for the values
themselves: a value can be infinite after one M-step and finite after the
next, and such a fit returns. When the last M-step left a value that is not
finite, `fit` raises `NumericalError` after the loop, naming the value that
was first not finite since the M-steps last left every one finite, with its
iteration, and the first such value after the last M-step; `_non_finite_hint`
may add a sentence. An E-step that raises `ValueError` after the last M-step
left a value that is not finite ends the fit with that error, raised from the
E-step's; any other error raised in the loop, by an E-step or under the
caller's error state, propagates as before. In both endings, when the E-step
of the iteration whose M-step first left such a value gave a sequence a
log-probability of -inf, the message names that iteration and the first such
sequence by its index, before the hint: `fit` gives each E-step an empty
list, `_estep_zero`, to which `_estep_sequence` appends the index of each
sequence of log-probability -inf, and keeps the first index of that
iteration's list.

A loop that breaks on the monitor's `converged` records it in a flag. Just
before `return self`, after the check of the last M-step's values, `fit` sets
`stop_reason_` from that flag and `monitor_` (`_stop_reason`): `"n_iter"`
without a break; `"monitor"` when the monitor's class redefines `converged`;
otherwise, when the last gain of `monitor_.history` is below the monitor's
`tol`, `"decrease"` for a fall of more than `_DECREASE_MARGIN` (2**-26, the
margin of `ConvergenceMonitor.report`'s warning) and `"tol"` for any other,
and `"n_iter"` when it is not. The difference is taken in the error state
`all="ignore"`: at the iteration count `converged` returns before it
subtracts, so two values of -inf there must raise no flag. The helper only
reads the monitor; no fitted value depends on it.

An M-step that normalizes rows (`transmat_` in `BaseHMM._do_mstep`,
`emissionprob_` in `CategoricalHMM`'s) calls `_normalize_rows`. It gives a
row whose update and expected counts are all zero the row it had before, and
records its index in `_mstep_kept`, a dict `fit` puts on the instance for the
length of each M-step. `fit` then logs one warning per parameter
(`DIFFERENCES.md`, "State without expected counts").

`_do_estep` splits `X` by `lengths` and, for each sequence:

1. computes the emission probability of every sample in every state
   (`_compute_likelihood`, or `_compute_log_likelihood` when
   `implementation="log"`, the default);
2. calls the kernel's forward and backward passes on that matrix with
   `startprob_` and `transmat_`, and turns the two lattices into the
   posterior probability of each state at each sample;
3. adds what the M-step needs to a dictionary of statistics
   (`_accumulate_sufficient_statistics`); for the transitions, the kernel
   computes the expected transition counts (`compute_log_xi_sum` or
   `compute_scaling_xi_sum`).

It runs these steps in one of two ways, chosen at the start of each E-step.

Sequence by sequence (`_estep_sequence`): the three steps for the first
sequence, then for the second, with the per-sequence kernel functions. This
is hmmlearn 0.3.3's loop.

By blocks. Consecutive sequences form a block of at most `_ESTEP_BLOCK_ROWS`
rows (4096) and at most `max(1, _ESTEP_BLOCK_ROWS // n_components)` sequences;
a longer sequence is a block alone. The E-step's thread count is `n_threads`,
and above 1 no more than the processors the process may use, as
`_usable_processors` reads them at each E-step (`os.process_cpu_count()`, else
the size of `os.sched_getaffinity(0)`, else `os.cpu_count()`; none reported, no
bound; on Python 3.13 and later, `-X cpu_count` and `PYTHON_CPU_COUNT` set the
count `os.process_cpu_count()` reports, which can be above or below those
processors); the parameter keeps its value. Above one thread, a block first
takes that many sequences whatever their rows, then goes on within the same
bounds, so that sequences longer than the bound are computed together. For a
block, `_do_estep` first computes steps 1 and 2 for all its sequences: the
emission matrix of the stacked rows, one call of the kernel's `estep_log` or
`estep_scaling`, and the posteriors of all rows by one call of
`_compute_posteriors_log` or `_compute_posteriors_scaling`. Then, sequence
after sequence in `lengths` order, it adds that sequence's posteriors to
`state_occupancy_` and calls `_accumulate_sufficient_statistics` with that
sequence's rows of each matrix. Every statistic is therefore summed per
sequence, in the loop's order. The transition counts are computed per sequence
too: by the per-sequence kernel functions at one thread, and above one thread
by the block call, one matrix per sequence, which the statistics hook reads
from the private attribute `_estep_xi_sum` that `_do_estep` sets for that
sequence's call and removes after it. A sequence that falls back to the log
functions computes its own.

The emission matrix of a block comes from one call of the emission hook
where a row's values do not depend on the other rows of the call
(`_lattice_by_rows`): the categorical models; `GaussianHMM` with
`spherical` or `diag` covariances when `X`, the means and the variances
are float64 arrays in C order with at most `numpy.getbufsize()` features;
`PoissonHMM` and `MultinomialHMM` for the arrays their shorter forms
accept. Otherwise the hook is called once per sequence and fills that
sequence's rows, with `_estep_values` set as in the loop: `full` and
`tied`, `GMMHMM`, `VariationalGaussianHMM`, and every other input.

Blocks are used only when the E-step's methods are the model class's own.
Each of the seven model classes is marked as the owner of its E-step
(`_block_estep`); `_takes_blocks` reads every name of `_ESTEP_HOOKS` on the
instance and compares it with the owner's method. A subclass that replaces
one of them, or an instance that carries one as an attribute, is computed
sequence by sequence, so its methods are called in the same order as
before. So is a class without an owner, a model with more states than
`numpy.getbufsize()`, and a categorical model whose `X` has more than one
column. So are two models whose likelihood warns or raises at every call,
from their parameters alone: a `GMMHMM` with a zero mixture weight, when
the caller's error state asks for the report its logarithm gives, and a
`VariationalGaussianHMM` whose scale matrix is singular or has an inverse
with a negative determinant; `_takes_blocks` tests both without a report.

Steps 1 and 2 of a block run with every floating-point report the caller's
numpy error state asks for turned into an error. When one is raised,
nothing of the block is used and its sequences are computed sequence by
sequence in the caller's state, after the error has been handled, so
numpy's warnings, errors and handler calls are those of the loop.

With `implementation="scaling"`, the kernel's `forward_scaling` raises
`ValueError` when the probabilities of a sample sum to less than 1e-300 over
the states. `_do_estep` recognises that error by the start of its message
(`_SCALING_UNDERFLOW`), never by its type, which the kernel's shape and
empty-input errors share, and computes that sequence with the log functions
instead (`_fit_log`): its statistics are accumulated with the log accumulator,
selected by the private class attribute `_accumulate_as_log`, which
`_do_estep` sets on the instance for that one call and deletes after it. When
the log forward pass gives the sequence a log-likelihood of minus infinity, a
`NumericalError` whose message starts with the same words and says the
sequence has probability zero is raised before the backward pass, with the
original error as its cause (`_raise_unless_finite`); a NaN raises the
original error again. The hooks are given one sequence, so the caller, which
knows its index in `lengths`, raises that error again naming the index, with
the same cause (`_raise_naming_the_sequence`, called by `_estep_sequence` and
by `_score_scaling` for the predictions). One warning is logged per E-step in
which a sequence fell back. The other sequences are computed as before, in
`lengths` order. In a block, `estep_scaling` flags such a sequence instead
of raising; `_do_estep` then calls `forward_scaling` on that sequence's
rows, which raises the error, and continues as above.

`_do_estep` also keeps the sequence it is computing in the private attribute
`_estep_values`, a list it sets on the instance before the sequence's first
hook and removes after its statistics, also when a hook raises. `GMMHMM` uses
it to compute its mixture densities once: `_compute_log_likelihood` adds each
state's weighted log-densities and their `logsumexp` to the list, and
`_accumulate_sufficient_statistics` reads them where hmmlearn 0.3.3 computes
them again. They are kept only when computing them again would give the same
values and report nothing: the hooks are the class's own, no floating-point
report the caller's numpy error state asks for was raised, every `logsumexp`
is finite, and the error state asks for the same reports when they are
read. When the densities are one mixture wide, nothing is kept but that
error state, with no test of the `logsumexp`, and the statistics write the
mixture posteriors as ones, the value hmmlearn 0.3.3 computes there. In
every other case, and outside `fit`, the statistics compute them again and
prediction sets nothing.

`GaussianHMM` and `GMMHMM` with `full` or `tied` covariances factor each
covariance once per E-step computed by blocks. Before the first block,
`_do_estep` calls `_compute_estep_factors` and keeps what it returns in the
private attribute `_estep_factors`; it drops them after the last sequence's
statistics, or when a hook raises. For `GaussianHMM` that is the covariance
array and, per state, the Cholesky factor and the log-determinant the `full`
and `tied` log-densities compute from the covariance alone (`tied`: one
factor for every state). For `GMMHMM` it is the covariance array and, per
state, one such pair per mixture component (`tied`: the state's one
covariance, factored once, its pair for every component). Every other class
returns `None`. `_compute_log_likelihood` (`GMMHMM`:
`_compute_log_weighted_gaussian_densities`, for each state) gives them to the
density while `_covars_` (`GMMHMM`: `covars_`) is still that array, so each
sequence's call makes its triangular solves with the array
`scipy.linalg.cholesky` returned, and `scipy.linalg.solve_triangular` takes
the same LAPACK path as without them. Nothing is kept, and every call factors
as in hmmlearn 0.3.3, when the covariances (`GMMHMM`: any state's) are not a
C-ordered float64 `numpy.ndarray` of the shape the means imply, or one of
them cannot be factored: the density then raises where it raised before. The
sequence-by-sequence E-step and the predictions factor at each call.
`tests/test_stats.py` compares the density with and without kept factors as
bytes, with its warnings and errors; `tests/test_emissions.py` compares a
`GMMHMM` state's weighted densities with and without them in the same way.

A covariance that `scipy.linalg.cholesky` refuses is factored again with
`1e-7` (`stats._RETRY_MIN_COVAR`) added to its diagonal
(`_cholesky_log_det`). When that retry returns, the covariance's key goes
into the collector held by the context variable `stats._REGULARIZED`, if one
is active: a set insert after the factorization, so the factor, the
log-determinant and every floating-point report are those of a call without
a collector. The key is the matrix's index in the call, 0 for the one `tied`
matrix that every state reads, after a `GMMHMM` state set by
`stats._matrices_of` in the loops over states (`_mixture_log_likelihoods`,
`_accumulate_sufficient_statistics`, `GMMHMM._compute_estep_factors`). `fit`
puts a new collector around each `_do_estep` call and adds the size of its
set, so each matrix counts once per E-step whether it was factored by
`_covar_factors`, by the density for each block or sequence, or again after
a block that reported; the block and the sequence-by-sequence E-steps give
the same count. A `GaussianHMM` or `GMMHMM` (`_counts_regularized`) stores
the sum in `n_covars_regularized_` and logs one warning when it is not 0.
The predictions (`score`, `score_samples`, `decode`, `predict`,
`predict_proba`, `aic`, `bic`) are wrapped by `base._logs_regularized`: the
outermost call holds a collector, the calls it makes add to it, and one
warning is logged when it returns with any key; nothing is written on the
model. `vhmm._unusable_full_scales` calls the density for a verdict inside
`stats._uncounted`, so the verdict is never counted.

The five attributes the E-step sets on the instance while it runs
(`_ESTEP_ATTRIBUTES`: `_estep_values`, `_estep_factors`, `_accumulate_as_log`,
`_estep_xi_sum`, `_estep_zero`) are no part of the model.
`_AbstractHMM.__getstate__` copies scikit-learn's state, the instance's own
`__dict__`, and leaves them out of the copy, so a pickle, `copy.copy` or
`copy.deepcopy` taken while `fit` runs holds none and the running E-step
keeps its own; `__setstate__` drops them from a state that holds them, as one
written during `fit` by 0.5.0 could. `_mstep_kept` is not one of them: a copy
taken during an M-step holds it, as it holds the parameters that M-step has
written.

`_do_estep` also sums the posteriors into `state_occupancy_`, the expected
number of samples in each state. `BaseHMM` returns the summed log-likelihood
as the lower bound; `VariationalBaseHMM` subtracts the KL divergences of its
posteriors from their priors, and runs the passes on subnormalized
probabilities (`_estep_begin`).

The `full` and `tied` log-densities, the covariance checks of `GaussianHMM`
and `GMMHMM`, the `covars_floor` floor and `get_stationary_distribution` give
`scipy.linalg` a float16 array as float32 and a finite long double one as
float64 (`_utils.as_lapack_dtype`), the conversion scipy makes itself and
deprecates from scipy 1.18 on. A long double array holding a NaN, an infinity
or a value beyond float64's range goes to scipy as it is, so that scipy tests
its finiteness before it converts it, as it did.

A model class supplies these hooks; the loop never changes per class:

| Hook | Does |
|---|---|
| `_init` | sets the starting parameters named in `init_params`, and any that is not yet set (k-means for Gaussian means, for instance, run on one thread with the options of `kmeans_params`, which the three classes that run it refuse there, first, when invalid); `VariationalCategoricalHMM` tests that its emission prior has no negative entry before it draws `emissionprob_posterior_` from it |
| `_check` | validates shapes (`GaussianHMM`'s `means_` among them), reading the model and writing nothing; in the five expectation-maximization models, also that probabilities sum to one with no negative entry and that emission parameters are finite; in the variational models only what both `fit` and a prediction read (`VariationalGaussianHMM`: no NaN in `means_posterior_`). `VariationalGaussianHMM` does not test there the shapes of its start and transition priors and posteriors, which no prediction reads |
| `_store_checked` | called by `fit` alone, after `_check`: stores what the checked parameters imply (`GaussianHMM`: `n_features` from `means_`, then, for the priors the M-step reads under `params`, that each is a number or an array of numbers, then their shapes, and the symmetry of a `full` or `tied` `covars_prior`); `GMMHMM`: for the priors the M-step reads under `params`, that each is a number or an array of numbers (a `None` covariance prior is its default), `weights_prior` under `"w"` finite and above 0, and the symmetry of a `full` or `tied` `covars_prior` under `"c"`; their shapes are tested where they are broadcast, in `_init` (`_priors_for`) and `_check`; `PoissonHMM`, under `"l"`: `lambdas_prior` and `lambdas_weight` numbers, of a shape that broadcasts to `lambdas_` without an added axis or of shape `(n_components,)`, finite and not negative; the variational models test there the values only `fit` reads: the shapes of the start and transition priors and posteriors, every prior and posterior finite (`beta_posterior_`: no NaN, and no infinity when `"m"` is not in `params`), with no negative entry but in the means, `scale_posterior_` and a `full` or `tied` `scale_prior_`, `beta_posterior_` above 0, and, whatever `params` is, a `full` or `tied` `VariationalGaussianHMM` `scale_prior_` symmetric and positive semi-definite to within rounding (`_semidefinite`, an elimination on Python floats that reads no LAPACK result); the base class tests `n_threads` and stores nothing |
| `_check_for_prediction` | called by `score`/`score_samples`, `decode` and `sample` after `_check`, never by `fit`: the variational models test there `startprob_`, `transmat_` and `emissionprob_` finite, non-negative and with rows summing to 1, `means_posterior_` and `covars_` finite (`_check` tests the means for NaN, as `fit` reads them too); the base class tests nothing |
| `_check_X` | checks `X` against the model after `_check`, reading only: its number of columns, or for the categorical models that each symbol is a whole number from 0 to `n_features - 1` and that `X` is not boolean; then, for the multinomial and Poisson models, that each count is a non-negative whole number. The base class checks nothing, so a model that brings its own likelihood takes `X` as it is |
| `_compute_likelihood` / `_compute_log_likelihood` | at least one implemented; the base class derives a missing one from the other |
| `_set_missing_estimates` | called by `fit` once, before the first iteration, in numpy's error state `all="ignore"`: sets each point estimate a prediction reads that is not set and that no M-step of the call will set (its letter not in `params`, or no iteration). The variational models set `startprob_`, `transmat_`, `emissionprob_` and `_covars_` there from the posteriors, by their M-step's expressions; the base class sets nothing |
| `_initialize_sufficient_statistics` | the empty dictionary of statistics |
| `_accumulate_sufficient_statistics` | adds one sequence's statistics |
| `_do_mstep` | sets the parameters named in `params` from the statistics. `VariationalGaussianHMM`, `full` with `"c"` and not `"m"`: tests each state's new scale matrix with no floating-point report and, when one can be used neither by a prediction nor by the next E-step, gives every state the scale update for its kept mean (`DIFFERENCES.md` has the expression) after the M-step's own lines, with no floating-point report; the sign of a matrix's determinant comes from `_determinant_sign`, an elimination on Python floats with no library routine. `diag` and `spherical` with `"c"` and not `"m"`: `_unusable_diagonal_scales` compares the entries of each state's new scale (a zero, or an odd count of negatives; a `spherical` scale counts once per feature) and, when a state's is unusable, gives every state the diagonal of that update (`_diagonal_scales_about_means`) after the M-step's own lines, with no floating-point report |
| `_non_finite_mstep_value` | after each M-step: the name of the first value of `_mstep_values` whose letter is in `params` and that holds NaN or an infinity, or `None`; reads and compares only. A subclass that extends the private table has its own values read |
| `_non_finite_hint` | a sentence for the error `fit` raises, given the name of the value that was first not finite: `BaseHMM`'s, for `startprob_` when `startprob_prior` has an entry below 1, states what the start update does with such a prior; empty elsewhere |
| `_generate_sample_from_state` | draws one observation, for `sample` |
| `_get_n_fit_scalars_per_param` | the free parameters, for the warning on too little data and for `aic` and `bic` |
| `_n_features_from_emissions` | the number of features the emission parameter implies (`means_`, `means_posterior_`, `emissionprob_`, `emissionprob_posterior_` or `lambdas_`) |

`n_features` is set by `fit` alone, from `X` (`GaussianHMM` stores the width
of `means_` in `_store_checked`); a prediction never sets it. `fit` writes no
other constructor parameter: each draw of the start builds its generator from
`random_state` (`check_random_state`) and keeps none; a `MultinomialHMM` built
with `n_trials=None` holds the row totals of its last `X` in
`_n_trials_from_X`, which `_check` and `sample` read through `_get_n_trials`;
`GMMHMM._init` holds the priors broadcast to the shapes of `_prior_shapes`, a
`None` covariance prior replaced by the default of `_covar_prior_defaults`, in
`_broadcast_priors` (`_priors_for`, after `_check_prior_shapes` has named a
prior that does not broadcast), which the M-step, its statistics and
`_store_checked` read.
`_get_n_features` returns it, or when it is not set the count the emission
parameter implies; `aic`, `bic` and a spherical `covars_` read it there.
`GaussianHMM` reads the width of `means_` once a `means_` of a valid shape is
set, and `n_features` otherwise, so an `n_features` an earlier fit left is not
read.
`_check_X` compares the columns of `X` with the count the emission parameter
implies, not with `n_features`, which an earlier fit may have left; the
categorical models, whose `n_features` is a constructor parameter and whose
`X` holds symbols, test the symbols against `_get_n_features`. Built
without `n_features`, the categorical models take it in `fit` from a kept
emission parameter (`"e"` not in `init_params`), refusing a larger symbol,
and count it from `X` otherwise; `VariationalGaussianHMM` reads it through
`_get_n_features`.
`implementation` is read through `_by_implementation`, which raises
`ValueError` for a value other than `"log"` or `"scaling"`.

In every model a parameter is converted to an array when it is assigned, by
a data descriptor on the class (`_ConvertedAttribute`): `startprob_` and
`transmat_` (`np.asarray`), the `emissionprob_` of `CategoricalHMM` and
`MultinomialHMM` and the `lambdas_` of `PoissonHMM` (`np.atleast_2d`), the
`means_` of `GaussianHMM` (`np.asarray`), and the `weights_`, `means_` and
`covars_` of `GMMHMM` (`np.array`, a copy). The variational models convert
their start and transition priors and posteriors (`np.asarray`), the
emission priors, posteriors and `emissionprob_` of `VariationalCategoricalHMM`
(`np.atleast_2d`), and the priors and posteriors of `VariationalGaussianHMM`
to float arrays, except that its degrees of freedom keep a number as given
(a `tied` model's) and convert anything else.
The value is kept in the instance's `__dict__` under the parameter's own name,
so `vars(model)` and a pickle hold what a plain attribute would.
The classes that read a parameter only their subclasses set (`_AbstractHMM`
and the emission classes) declare it with a class annotation and no value,
for the type checker: an annotation makes no attribute, so a model has each
parameter only once it is set.
`_AbstractHMM.__setstate__` assigns these parameters again, so a pickle that
holds one as a list loads it as an array. `_check` therefore only reads.
The `covars_` of `GaussianHMM` and `VariationalGaussianHMM` is a property over
`_covars_`: it returns one full matrix per state (`fill_covars`, which raises
`ValueError` for a `covariance_type` it does not know); its setter
stores a copy, reduced to the type's layout when it is given one full matrix
per state of the type's form (`_utils._covars_to_store`), and the M-steps
write `_covars_` directly.

`score` runs the forward pass alone; `score_samples`, `predict_proba` and
`decode(algorithm="map")` run the forward and backward passes; none of them
fits. `predict_proba(filtered=True)` runs the forward pass alone (`_score`
with `filtered`) and normalises each row of the forward lattice: under
`"log"` with `log_normalize`, under `"scaling"` the rows the kernel already
divided by their sums, divided by their sums again; a sequence that falls
back gets the `"log"` rows. With `implementation="scaling"` these calls
compute a sequence whose scaled forward pass underflows with the log
functions (`_score_log`), as the E-step does, and log one warning per call;
`decode(algorithm="map")` takes the posteriors of one `score_samples` call
over every sequence (`_decode_map`).
A sequence whose log-probability is minus infinity is logged once per call,
with the count and the index of the first such sequence: by `_score_log` when
it computes posteriors (`score_samples`, `predict_proba` filtered or not, and
MAP `decode`) under `"log"`, and by Viterbi `decode` under either
implementation; `score` logs none. Each, and `decode`, runs `_check` and then
`_check_X` on `X` before it is split into sequences (`_check_for_prediction`
between them); none writes to the model. `decode` with `algorithm="viterbi"`
calls the kernel's `viterbi`. `sample` is a Python loop over the transition
matrix and `_generate_sample_from_state`; it refuses fewer than one sample.

## The C++ kernel

`ext/_hmmc.cpp` holds the recursions that loop over every sample and every
pair of states. It knows nothing about emissions: it receives the emission
probabilities (or log-probabilities) of one sequence as a matrix of shape
`(n_samples, n_components)` (the two block functions below take the matrices
of several sequences stacked), already computed by the emission code (in
numpy, or for some inputs by the emission loops below). Every argument is a
float64 array, apart from the block functions' lengths (integers), their
choice of transition counts (a boolean) and their number of threads (an
integer).

| Function | Takes | Returns |
|---|---|---|
| `forward_log` | start probabilities, transition matrix, emission log-probabilities | the log-likelihood and the forward lattice, in log space |
| `backward_log` | the same | the backward lattice, in log space |
| `forward_scaling` | start probabilities, transition matrix, emission probabilities | the log-likelihood, the forward lattice and the scaling factor of each sample |
| `backward_scaling` | the same, and the scaling factors | the backward lattice, scaled with those factors |
| `compute_log_xi_sum` | forward lattice, transition matrix, backward lattice, emission log-probabilities | the expected transition counts, in log space |
| `compute_scaling_xi_sum` | forward lattice, transition matrix, backward lattice, emission probabilities | the expected transition counts |
| `viterbi` | start probabilities, transition matrix, emission log-probabilities | the log-probability of the best path and the path |
| `estep_log` | start probabilities, transition matrix, the emission log-probabilities of several sequences stacked in one matrix, the number of rows of each sequence, whether the transition counts are wanted, the number of threads (default 1) | for each sequence what `forward_log`, `backward_log` and `compute_log_xi_sum` return: the log-likelihoods, the stacked forward and backward lattices, and one matrix of expected transition counts per sequence, in log space |
| `estep_scaling` | the same, with emission probabilities | the same from the three scaling functions, and one flag per sequence |

`forward_scaling` raises `ValueError` when the probabilities of a sample sum
to less than 1e-300 over the states, with a message that starts "forward pass
failed with underflow", as hmmlearn 0.3.3's does. A shape that does not match
raises `ValueError`, and so does a matrix with no rows (a sequence without
samples) or no columns (a model without states): the recursions use unchecked
accessors, and hmmlearn 0.3.3's kernel indexed outside its arrays there. Each
function releases the GIL while it loops.

`estep_log` and `estep_scaling` run the three recursions for each sequence of
a block with the statements of the per-sequence functions; they take the
logarithm of the start probabilities and of the transition matrix once per
call and release the GIL once for the whole block. At one thread they
compute the sequences one after the other on the calling thread and start no
thread. Above one thread (at most one per sequence) the calling thread
starts the others (`std::thread`) and works too; each thread takes the next
sequence not yet taken (an atomic counter) and computes it whole, in its own
scratch, into that sequence's rows and entries, so the results do not depend
on which thread computed what. The threads start in the calling thread's
floating-point environment; the exception flags they raise are raised on the
calling thread after they are joined, and an exception thrown in one is
rethrown there. When the system refuses a thread, the threads that started
and the calling thread compute every sequence. A count below 1 raises
`ValueError`. Where `forward_scaling` raises for a sequence, `estep_scaling`
raises nothing: it sets that sequence's flag, fills its results with NaN and
goes on. The lengths count rows of the stacked matrix. `_do_estep` calls
them for the models it computes by blocks, with the E-step's thread count
(above) clamped to the block's sequences, and asks for the transition
counts above one thread when `params` contains `"t"`.
`tests/test_hmmc.py` compares them with the per-sequence functions as
bytes, `tests/test_estep_blocks.py` compares fits computed by blocks
with fits computed sequence by sequence, and `tests/test_kernel_threads.py`
compares the block functions and fits on several threads with one thread,
the block functions also under a rounding mode set on the calling thread,
and the exception flags a call leaves there.

The kernel's source is hmmlearn 0.3.3's apart from that check, the module's
package name and the two block functions.

## The emission loops

`ext/_emissionsc.cpp` is a second extension module. It holds loops that stand
for numpy expressions of the emission code; the Python caller uses a loop only
for the arrays, and for one loop only on the machines, on which the tests
compare it with its expression as bytes, and keeps numpy for the rest.
`setup.py` passes the compiler `-ffp-contract=off` for this module on every
platform but Windows, where MSVC does not take the option: a product and the
sum it feeds are rounded one after the other and are not fused into one
instruction. `hmmcraft._hmmc` is built without the option.

| Function | Takes | Returns |
|---|---|---|
| `log_density_diag` | samples, means, variances per state and feature, and per state the term of the log-density that does not depend on the sample | the log-density of each sample in each state, or `None` when one of them is not finite |
| `weighted_outer_sum` | the weight of each sample in each state, and the samples | for each state the sum over the samples of the weight times the outer product of the sample with itself, shape `(n_components, n_features, n_features)`, or `None` when an entry is not finite |

`log_density_diag` is the loop behind `stats.log_multivariate_normal_density`
for `diag` and `spherical`. hmmlearn 0.3.3 computes that density as one numpy
expression with three temporaries of shape
`(n_samples, n_components, n_features)`. The loop makes, for each sample and
state, the same subtraction, square and division, adds the features in the
order numpy adds a contiguous row (in order below 8 terms, in eight running
sums up to 128, by halves above), adds the term Python computed with numpy's
`log`, and multiplies by -0.5. No product in it is added to anything, so its
result does not depend on the option above. `stats.py` calls it only when `X`,
the means and the variances are `numpy.ndarray` itself (no subclass), float64
in native byte order, C-contiguous and aligned, of matching shapes with no
empty dimension; when the number of features is at most `numpy.getbufsize()`
(numpy can add a longer row in pieces); and when `numpy.geterr()["under"]` is
`"ignore"` (the loop reports no underflow). The function takes its arrays as
they are, raises `ValueError` for one it would have to convert, and releases
the GIL while it loops. For every other input, and when the loop returns
`None`, Python evaluates the numpy expression, so those values, warnings and
errors are numpy's. `tests/test_stats.py`, installed with the package,
compares the two paths as bytes on seeded random data.

`weighted_outer_sum` is the loop behind the statistic `obs*obs.T` of the
`full` and `tied` covariances, which
`BaseGaussianHMM._accumulate_sufficient_statistics` collects for `GaussianHMM`
and `VariationalGaussianHMM`. hmmlearn 0.3.3 computes it as
`numpy.einsum('ij,ik,il->jkl', posteriors, X, X)`. The loop starts from zeros
and, sample after sample, adds `(weight * x[k]) * x[l]` to entry
`[state, k, l]`, each product and each sum rounded on its own. The second
product feeds the sum, so this loop depends on the option above:
`tests/test_emissionsc.py` holds a case whose result changes in its last bit
when a compiler fuses the two, and compares the loop with the same operations
done one numpy call at a time. Whether `numpy.einsum` gives those bytes
depends on how numpy's own loop was compiled, so `_emissions.py` uses the C++
loop only on 64-bit x86 (`platform.machine()` is `x86_64` or `AMD64`, in a
64-bit Python), where `tests/test_emissions.py` compares it with
`numpy.einsum` as bytes, and calls `numpy.einsum` on every other machine, as
hmmlearn 0.3.3 does. The arrays must be as for `log_density_diag`:
`numpy.ndarray` itself, float64 in native byte order, C-contiguous and
aligned, with one row per sample and no empty dimension. One state with one
feature is left to numpy, which adds a single output entry in pieces of 8192
samples, another order. The error state is not a condition: `numpy.einsum`
reports no floating-point error, and neither does the loop. When the loop
returns `None`, `numpy.einsum` computes the statistic. The result is a new
array; adding it to the statistics stays in Python.

## What the package promises

**Each release's fits are checked to equal the previous release's, bit for
bit; a difference is named in `CHANGES.rst` and `DIFFERENCES.md`.**
`scripts/bit_equality.py` fits every model class, covariance type and
implementation with this package and with a reference, in two environments
with the same versions, on synthetic data generated inside the script from a
fixed seed, with one thread, and compares every fitted array, the
log-likelihood, both decodes and a drawn sample as bytes, not within a
tolerance. The reference is the previous release, built from its commit
(`ref_tag` in `scripts/ci_bit_equality.sh`); a change that moves a fit fails
the check, unless an exception named against that release describes its
shape. A case may name the first release that runs it, the first with the
option it uses or the branch it reaches: an older release's dump and
hmmlearn's leave it out, and `compare` reports it apart from the differences.
Up to 0.6.0 the reference was hmmlearn 0.3.3; until 1.0 that comparison still
runs, with the exceptions `DIFFERENCES.md` names, as a report that does not
fail the cell.
`DIFFERENCES.md` names the data and, for the comparison with hmmlearn 0.3.3,
the versions, the platform and the results up to 0.6.0; the claim covers
those checks and nothing beyond them. Both CI cells (`ci.yml`) run both
comparisons on every pull request and every week, each with the reference
installed at the same versions as the package.

### Step 1 and step 2

The fork changes fits in two steps.

**Step 1** is the fork up to 0.6.0: hmmlearn 0.3.3 under a new name,
with newer minimum versions, wheels, CI, and the changes listed in
`DIFFERENCES.md` under "Differences from hmmlearn 0.3.3". Each row of that
table says what changes. Its last column names the option whose default
keeps 0.3.3's result, or says "none" where no option does; some of the
"none" rows change a fit. The same file lists the exceptions of the
comparison with hmmlearn 0.3.3, which excuse the differences the check's
cases reach, and the results recorded up to 0.6.0: equal to 0.3.3's apart
from those exceptions, on the data and versions each result names.

**Step 2** begins after 0.6.0. A change may move a fit, with an option or
without one; each is named in `CHANGES.rst` and `DIFFERENCES.md` and ships in
a minor release, or in a patch release when it only makes a fit that depended
on memory placement come out the same on every run (`RELEASING.md`).
Equality is checked against the previous release, and against hmmlearn 0.3.3
as a report until 1.0.
