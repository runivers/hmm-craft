# Differences from the previous release and from hmmlearn 0.3.3, and the check

Each release of hmm-craft aims to fit every model exactly as the release
before it does; up to 0.6.0 the aim was to fit every model exactly as
hmmlearn 0.3.3 does. "Exactly" means every fitted array, the score and the
decode equal as bytes, not close. This file lists the differences from the
previous release, then those from hmmlearn 0.3.3, and describes the check
that finds them.

## Differences from the previous release

The differences since 0.6.0. A change that moves a result of the check against
the previous release is listed here and in `CHANGES.rst`.

| Item | What changes | Option |
|---|---|---|
| Error of an E-step after a parameter not finite | When an E-step raises `ValueError` after the M-step before it left a parameter NaN or infinite, `fit` raises the `NumericalError` that names the parameter first not finite and the M-step that left it, and says the fit ended in the E-step that followed it; the E-step's error is its cause. 0.6.0 raised the E-step's error, such as numpy's `array must not contain infs or NaNs` from SciPy's factorization of a `full` or `tied` covariance. No fitted value changes, and the fit raises at the same point. In the check, exception E15, with E18 for the class. | none |
| Error of a sequence of probability zero | With `implementation="scaling"`, the `NumericalError` for a sequence of probability zero names the first such sequence by its index among the sequences of `X`, counted from 0: after the same first words, "forward pass failed with underflow; a sequence has probability zero under the model", it ends "(the first at index 1; its log-probability is -inf)" for the second sequence, where 0.6.0's ended "(its log-probability is -inf)". `fit`'s `NumericalError` for a parameter not finite, raised when its loop ends or from a later E-step (the row above), adds a sentence when the E-step that ran before the M-step it names, in the same iteration, gave a sequence probability zero: the sentence names that iteration and the first such sequence by its index. That happens under `"log"`; under `"scaling"` such an E-step raises the error above. No fitted value changes, and every call raises at the same point. In the check, exception E16, for the `"scaling"` error, with E18 for the class. | none |
| State without expected counts | In an M-step that updates `transmat_` (`"t"` in `params`), a state keeps the `transmat_` row it had before that M-step when its expected transition counts are all exactly zero (no expected transition leaves it) and its row of the update is all zeros. In a `CategoricalHMM` M-step that updates `emissionprob_` (`"e"`), a state keeps its `emissionprob_` row the same way when its expected counts of every symbol are exactly zero (its posterior probabilities sum to zero) and its row of the update is all zeros. With a prior of at most 1 in every entry, as the default 1 is, the first condition gives the second. 0.6.0 set each such row to zeros, and every prediction on a model `fit` returned with one raised `ValueError` naming the row sums. Later iterations compute with the kept row where 0.6.0 computed with the row of zeros. A fit that keeps a row ended in 0.6.0 with a row of zeros, and it can differ from that fit in more than the kept rows: with an `emissionprob_prior` above 1, for example, a state that kept its `transmat_` row can get expected transitions at a later iteration, which updates that row again, and from that iteration on the values of `monitor_.history` and every row of `transmat_` and `emissionprob_` can differ. At each iteration where a row is kept, `fit` logs one warning per parameter, naming the iteration, the parameter and the states by index, counted from 0, for example "In the M-step of iteration 1, the update of transmat_ gave a row of zeros to the states [1, 2], whose expected counts were all zero; each keeps the row it had before that M-step." 0.6.0's warning "Some rows of transmat_ have zero sum because no transition from the state was ever observed.", logged after an M-step that left such a row when another iteration followed, is no longer logged. A row whose update is not all zeros is normalized as before: a prior above 1 on an entry gives the row mass (for `transmat_`, on an entry that is not 0; an entry of 0 stays 0). A row with an expected count above zero is updated as before too: a prior below 1 can still clip it to zeros, as in 0.6.0, and that iteration logs nothing for it; at each later iteration the state has no expected count, so the row it keeps is that row of zeros: the warning names the state, and every prediction raises as in 0.6.0. The updates of the start probabilities, of the variational models and of the other models' emission parameters are unchanged; a `MultinomialHMM` state without posterior mass still gets NaN emission probabilities. When the statistics of a later iteration are NaN, a kept row that is not all zeros becomes NaN in every entry, where 0.6.0's row of zeros stayed zeros; such a fit ends with `fit`'s error for a parameter that is not finite, as it did in 0.6.0. In the check, exception E17. | none |
| Row totals after a refused fit | With `n_trials=None`, a `MultinomialHMM` whose `fit` raises before its first M-step holds the row totals it held before the call, or none: `score`, `score_samples`, `decode`, `predict`, `predict_proba`, `aic`, `bic` and `sample` then raise "n_trials must be set", as on a new model, until a `fit` returns or `n_trials` is set. 0.6.0 kept the refused `X`'s totals when the model held none, and when the first E-step raised (such as on an unknown `implementation`) replaced those of an earlier `fit` by them. No fitted value changes; the check does not see it, as it probes a model only after a `fit` that returned. A model pickled by 0.6.0 keeps the totals it holds. | none |
| Class of the numerical errors | `fit`, the predictions and `stats.log_multivariate_normal_density` raise `hmmcraft.exceptions.NumericalError`, a subclass of `ValueError`, in place of `ValueError` for three failures of a computation on values that passed the model's checks: a `full` or `tied` covariance that cannot be factored (Cholesky) even after `1e-7` is added to its diagonal; `fit`'s error for a parameter that is not finite, raised when its loop ends or from a later E-step; and, with `implementation="scaling"`, the error for a sequence of probability zero. The messages, the causes and the points where they are raised are unchanged, and `except ValueError` still catches them; a test of `type(error) is ValueError`, or of the class name, no longer does. An argument or a model refused before computing still raises `ValueError`, and the errors of numpy, SciPy and the compiled kernel keep their class. No fitted value changes. In the check, exception E18. | none |
| Priors refused at `fit` | With `"l"` in `params`, `PoissonHMM.fit` raises `ValueError` naming `lambdas_prior` or `lambdas_weight`, at the start of the fit whatever `n_iter` is, for: a value that is not a number or an array of numbers (`None`, a string, bytes, a complex number, a ragged sequence, an object array holding `None`, a string or a complex number); an array that does not broadcast to `(n_components, n_features)`, as `np.broadcast_to` does, without an added axis, unless its shape is `(n_components,)`: a one-dimensional array whose length is not 1, `n_components` or `n_features`, an empty one, two axes with rows not 1 or `n_components` or columns not 1 or `n_features`, and three or more axes, `(1, 1, 1)` included; NaN, an infinity, and a negative entry. With `n_iter=0`, 0.6.0 returned the model for each of them. With iterations, it raised in the first M-step an error that named neither prior for a value that is not a number (`TypeError` for `None`, NumPy's `UFuncTypeError` for a string or bytes, its `ValueError` for a ragged sequence), except a complex number, which gave a complex `lambdas_` that `score` refused with `TypeError` after one iteration, as more iterations did; it raised NumPy's broadcast `ValueError`, naming neither prior, for a shape that does not broadcast, while one that broadcasts with an added axis, such as `(1, 1, 1)`, returned after one iteration a `lambdas_` of shape `(1, n_components, n_features)` that `score` refused ("lambdas_ must have shape"), and raised the broadcast error with more. NaN, or an infinite `lambdas_prior`, ran every iteration and raised the error for a parameter not finite, naming `lambdas_`; an infinite `lambdas_weight`, of either sign, set every rate to 0 in one iteration, a model that scores `-inf`, and with more iterations raised that error naming `startprob_`. A negative entry fitted. `GaussianHMM.fit` and `GMMHMM.fit` raise it too, naming the prior, at the start of the fit whatever `n_iter` is, for a prior the M-step reads under `params` (`means_prior` and `means_weight` with `"m"` or `"c"`, `covars_prior` and `covars_weight` with `"c"`, a `GMMHMM` `weights_prior` with `"w"`) that is not a number or an array of numbers, as listed above; `None` stays accepted for a `GMMHMM` `covars_prior` and `covars_weight`, whose default it is. Whatever `n_iter` was, 0.6.0 raised NumPy's `ValueError` for a ragged sequence, and for a `full` or `tied` `covars_prior` a `TypeError` from the symmetry test (NumPy's `DTypePromotionError` for a string or bytes). For the other priors it returned the model with `n_iter=0`, and with iterations raised a `TypeError` (NumPy's `UFuncTypeError` for a string or bytes) in the first E-step or M-step. None of these errors named the prior. A complex prior fitted, to complex `means_`, `covars_` or `weights_` that `score` accepted, or raised, in the fit or in a later prediction, an error that named no prior. With `"w"` in `params`, `GMMHMM.fit` also raises it for a `weights_prior` entry that is NaN, an infinity, 0 or below 0; entries between 0 and 1 stay accepted. With `n_iter=0`, 0.6.0 returned the model for each. With iterations it fitted an entry of 0 or below (the row "`GMMHMM` negative mixture weights" under "Differences from hmmlearn 0.3.3" gives its update) and, for NaN or an infinity, raised after the first M-step the error for a parameter not finite, naming `weights_`, or SciPy's error from a later E-step. `GMMHMM.fit` and the predictions name a prior that does not broadcast, as `np.broadcast_to` does, to the shape the M-step reads it with ("weights_prior must broadcast to shape (n_components, n_mix), actual shape: ..."), where 0.6.0 raised NumPy's broadcast `ValueError`, which named no prior, and a ragged sequence, whatever `params` is, as not numbers: no shape is newly refused. `GaussianHMM`'s error for a `covars_weight` that is not a number names the covariance type, as its error for `means_weight` does. Every accepted value fits as in 0.6.0. In the check, no exception: its `PoissonHMM`, `GaussianHMM` and `GMMHMM` cases give accepted priors. | none |
| Variational priors and posteriors refused at `fit` | `VariationalCategoricalHMM.fit` and `VariationalGaussianHMM.fit` raise `ValueError` naming the parameter, at the start of the fit whatever `params` and `n_iter` are, for a negative entry in `startprob_prior_`, `startprob_posterior_`, `transmat_prior_`, `transmat_posterior_`, `emissionprob_prior_`, `emissionprob_posterior_`, `beta_prior_`, `dof_prior_`, `dof_posterior_` or a `diag` or `spherical` `scale_prior_` ("dof_prior_ must not have negative entries, got a minimum of -0.3", the message of the same test on `startprob_` in a prediction), and for a `beta_posterior_` with an entry of zero or below, `-inf` included ("beta_posterior_ must be above 0, got a minimum of 0"). A negative `emissionprob_prior` is named before `fit` draws `emissionprob_posterior_` from it, where 0.6.0 raised NumPy's "alpha <= 0". 0.6.0 did not refuse the others: depending on the value, `params` and the data, a negative entry could make `fit` raise its error for a parameter not finite when its loop ended, or return a model, some with lower bounds of `inf`, `-inf` or NaN in `monitor_.history`, or with a `startprob_`, `transmat_` or `emissionprob_` holding a negative entry that the next prediction refused, naming it; a zero `beta_posterior_` raised `LinAlgError` "Singular matrix" in the first iteration, whatever `params` was; `-inf` with `"m"` in `params` returned the model, its first lower bound NaN; with `n_iter=0` every such value returned the model. Zero entries elsewhere stay accepted, as do a negative `diag` or `spherical` `scale_posterior_`, which a fit that keeps its means can reach, and a `beta_posterior_` of `inf` when `"m"` is in `params`; a zero `emissionprob_prior` that `fit` draws `emissionprob_posterior_` from still raises NumPy's "alpha <= 0", as in 0.6.0. With `covariance_type="full"` or `"tied"`, `VariationalGaussianHMM.fit` raises `ValueError` naming `scale_prior_`, at the start of the fit whatever `params` and `n_iter` are, for a prior that is not symmetric, as `np.allclose` tests it ("scale_prior_ must be symmetric with covariance_type=...", the test of a `GaussianHMM` `covars_prior`), and for one that is not positive semi-definite ("scale_prior_ of state 1 must be positive semi-definite with covariance_type="full"", naming the first state refused; no state for `"tied"`). The matrix tested is the symmetric one its lower triangle gives, as the density's factorization reads it. A diagonal entry below zero refuses it, whatever its size; then an elimination in double precision, by comparisons and with no library routine, so that a matrix gets one verdict on every platform, refuses it when it shows the matrix is not positive semi-definite. A comparison of stored entries, which the elimination has not changed, is exact; one that reads an entry the elimination computes allows a margin of `1024 * n_features` machine epsilons relative to the largest entry in size. The margin accepts a matrix singular to within rounding, and also one that is not positive semi-definite only within it, such as the badly scaled `[[1e20, 1e9], [1e9, 1e-3]]`, whose second pivot is computed, which fits as in 0.6.0. 0.6.0 accepted every such prior: the lower bound reads it at every iteration, whatever `params` is, and with `"c"` the M-step adds it to every scale matrix. A prior with a negative determinant, such as `diag(1, -1)`, ran every iteration with NaN lower bounds in `monitor_.history`, each with a `RuntimeWarning` "invalid value encountered in log", and returned a model that `score` accepted, without `"c"` in `params` and, for some such priors, with it; with `"c"`, others made `fit` raise its error for a parameter not finite (`diag(1, -1000)`, or `[[1, 30], [30, 1]]` with `"full"`). With `"c"` in `params`, a negative definite prior gave covariances that every prediction refused (`-1000` times the identity), `fit`'s error for a parameter not finite from a later iteration (`-10` times the identity with `"full"`), or a model that scores (the same with `"tied"`); without `"c"`, a model that scores. `diag(0, -1)` gave lower bounds of `-inf`, and with `n_iter=0` every such prior returned the model. An asymmetric prior fitted; with `"c"` in `params`, to asymmetric covariances that `score` accepted. Every positive semi-definite prior stays accepted, singular ones included: the zero matrix gives lower bounds of `-inf`, as a `diag` or `spherical` prior of zeros does, as in 0.6.0. Every accepted value fits as in 0.6.0. In the check, no exception: its variational cases hold no negative entry and no zero `beta_posterior_`, and its `VariationalGaussianHMM` cases use the default `scale_prior`. | none |
| Variational predictions refused | In `VariationalCategoricalHMM` and `VariationalGaussianHMM`, `score`, `score_samples`, `predict`, `predict_proba`, `decode` and `sample` raise `ValueError` naming the parameter for a row of `startprob_`, `transmat_` or a `VariationalCategoricalHMM` `emissionprob_` whose sum differs from 1 by more than the sum test's tolerance ("transmat_ rows must sum to 1 (got row sums of [1.1 1. ])", the test and message of the five expectation-maximization models), and for an infinite entry in a `VariationalGaussianHMM` `means_posterior_` or `covars_`, with every covariance type ("means_posterior_ must contain only finite values", `GaussianHMM`'s message). The sums are tested after the entries' finiteness and sign, so a row with NaN, an infinity or a negative entry keeps its message, as does a NaN `means_posterior_` or `covars_`; `emissionprob_` is tested when it is set, as before. 0.6.0 returned values for most such models: with a row off 1, a score that is not a log-likelihood, states, and from `sample` draws of another chain than the one scored; with an infinite mean or variance in a `spherical` or `diag` model, values in which that state had probability zero, or NaN scores and posteriors when a mean and its variance were both infinite, and from `sample` infinite draws or `LinAlgError`, depending on the states drawn; with `full` or `tied`, `score`, `score_samples`, `predict`, `predict_proba` and `decode` raised SciPy's "array must not contain infs or NaNs", which did not name the parameter, and `sample` could return observations, infinite ones included, or raise `LinAlgError`, depending on the states it drew. `fit` is unchanged. The rows it writes, posteriors over their totals, pass the test unless a total overflows (entries near the largest double), which gives a row of zeros that the next prediction refuses; a `VariationalGaussianHMM` fitted with `n_iter=0` from a `dof_posterior_` with a zero entry stores infinite covariances, refused too; 0.6.0 returned values for these two models or raised an error that did not name the parameter. A `startprob_`, `transmat_` or `emissionprob_` assigned before `fit` and kept by it (its letter not in `params`) is tested as assigned. In the check, no exception: no case predicts from such a model. | none |
| `stop_reason_` | New attribute after `fit`, on every model: why its iterations ended. `"tol"` when the last change of the log-likelihood (of the lower bound in a variational model) is below the monitor's `tol`, `"decrease"` when that change is also a fall of more than the square root of float64's machine epsilon, the margin below which `ConvergenceMonitor.report` logs no warning, `"n_iter"` when the iterations ran out without that (or none ran), and `"monitor"` when a monitor whose class redefines `converged` stopped the loop. When the tolerance is met at the last iteration, the value is `"tol"` or `"decrease"`, not `"n_iter"`. `monitor_.iter` holds the number of iterations run. `fit` removes the attribute once it has accepted its arguments and sets it only when it returns. The stopping rule and every fitted value are unchanged. In the check, exception E19. | none (new) |
| `n_covars_regularized_` | New attribute after `fit` of a `GaussianHMM` or `GMMHMM`: how many times a `full` or `tied` covariance matrix could be factored (Cholesky) only with `1e-7` added to its diagonal, which the density does when the plain factorization fails, each matrix counted once per E-step however many sequences or blocks read it (a `GMMHMM` has one matrix per state and component for `full`, one per state for `tied`). The `1e-7` is the density's own, not the model's `min_covar`. It is 0 for `spherical` and `diag`. When it is not 0, `fit` logs one warning on the `hmmcraft.base` logger, "fit: <n> times a covariance matrix could not be factored and was used with 1e-07 added to its diagonal (once per matrix and E-step); see n_covars_regularized_." `fit` removes the attribute once it has accepted its arguments and sets it only when it returns. A prediction of any model (`score`, `score_samples`, `decode`, `predict`, `predict_proba`, `aic`, `bic`) that used such a covariance sets no attribute and logs one warning per call, "<n> of the model's covariance matrices could not be factored and were used with 1e-07 added to their diagonal." Whether a matrix singular up to rounding can be factored depends on the LAPACK library, so the count, like the fit itself, can differ between platforms for such a matrix. No fitted value changes. In the check, exception E20. | none (new) |

## Differences from hmmlearn 0.3.3

The differences up to 0.6.0, the last release held to hmmlearn 0.3.3.

| Item | What changes | Option |
|---|---|---|
| Spherical covariances | `GaussianHMM(covariance_type="spherical").covars_` has one matrix per state, as documented; 0.3.3 returned one per state and feature. `sample()` draws each state with its own variance; in a fitted model 0.3.3 drew state `k` with the variance of state `k // n_features`, which is right with one feature and, with at least as many features as states, uses the variance of the first state for every state. No fit moves, and the stored variances are unchanged. | none |
| Assigning `covars_` | The `covars_` of a `GaussianHMM` or a `VariationalGaussianHMM` returns one full matrix per state for every covariance type, and that array can now be assigned back: `target.covars_ = source.covars_` gives a `target.covars_` equal to `source.covars_`, byte for byte. Matrices of shape `(n_components, n_features, n_features)` given to a `spherical`, `diag` or `tied` model are stored in the type's own layout when they have its form, tested exactly: zero off the diagonal (`spherical`, `diag`), one value on the diagonal of each matrix (`spherical`), the same matrix for every state (`tied`); a NaN matches only a NaN. Other such matrices raise `ValueError` naming the form, unless the type's test of its own layout accepts them, as before. 0.3.3 refused them for `diag`, for `tied` but in the case below, and for `spherical` with more than one feature; with one feature it stored them as given and every prediction raised numpy's `ValueError`. Given to a `tied` model with as many states as features, a stack of one matrix whose rows are each nearly constant passes 0.3.3's symmetry test, which compares the stack with its transpose over all three axes; with scipy 1.18.1 (not 1.11.2), when its eigenvalue test passes too, 0.3.3 stored the stack, and its `covars_` returned `n_components ** 2` matrices. This package stores the one matrix when that matrix is symmetric and positive-definite, with the same score; another stack those tests accept, such as one of `[[3, 3], [1, 1]]`, is stored as given, as before, and one of `[[1, 1], [1, 1]]` is refused by both packages. A `spherical` array of shape `(n_components, n_features)` must hold one value in each row: unequal values raise `ValueError`. 0.3.3 kept them, scored each feature with its own variance as a `diag` model would, and reported one matrix per state and feature; a model pickled with such an array loads and keeps it, and its `covars_` reports each state's mean variance. Equal values are stored as given, as before. No fit changes. | none |
| MAP decode | `decode(algorithm="map")` returns the sum of the log of the posterior probability of each chosen state. 0.3.3 returned the sum of the probabilities, a number between 0 and the number of samples. The states are unchanged. | none |
| `normalize(a, axis=0)` | A slice that sums to zero gives zeros. 0.3.3 gave NaN and a `RuntimeWarning`. | none |
| Invalid `lengths` | `lengths` must be a one-dimensional array of positive integers: an empty or two-dimensional array, a single integer, or an entry that is zero, negative, a float or a boolean raises `ValueError` in `fit` (before its start is computed), `score`, `score_samples`, `decode`, `predict` and `predict_proba`. 0.3.3 flattened a two-dimensional array and read a single integer as one sequence (the variational models' `fit` raised `TypeError` on a two-dimensional list and on a single integer), counted a boolean entry as 1 and raised `TypeError` for a float. It accepted zero and negative entries when the total matched. `numpy.split` reads a negative entry as an index from the end, so some split `X` differently; a zero entry, and some negative ones, gave the kernel a sequence without samples, and the kernel then indexed outside its arrays: `score` and `decode` returned wrong values with no error, `score` with `implementation="scaling"` raised an underflow error, and `fit` raised once it iterated. The kernel's functions now also raise `ValueError` for a matrix with no rows or no states. Valid `lengths` give the same results. | none |
| Invalid parameters and input | `ValueError` naming the parameter for: a `GaussianHMM` `means_` not of shape `(n_components, n_features)`; a `GMMHMM` `means_` that is not three-dimensional when `n_features` is not set; an `implementation` other than `"log"` or `"scaling"` (in `fit`, `score`, `score_samples`, `predict_proba` and `decode(algorithm="map")`); an `n_components` less than 1 (in `fit`, before its start). `sample()` of fewer than one sample also raises; a number of states or of samples of at least 1 that is not an integer, `n_components=True` included, fails as it did. 0.3.3 raised `IndexError`, `KeyError`, `ZeroDivisionError`, `TypeError` or a `ValueError` that did not name the parameter, scored a `GaussianHMM` whose `means_` had one row, and returned one sample for `sample(0)` and `sample(-1)`. Before `n_features` is known, `aic` and `bic` return their value, with the number of features taken from the emission parameter; 0.3.3 raised `AttributeError` (`TypeError` for a `CategoricalHMM`). The `covars_` of a `GaussianHMM` or a `VariationalGaussianHMM` returns its value then too, where 0.3.3 raised `AttributeError`: a `diag`, `full` or `tied` one needs no number of features, so `hasattr(model, "covars_")` is true where it was false; a `spherical` one takes it from `means_` (`means_posterior_` for the variational model), and with neither the means nor `n_features` set, or with means of the wrong shape, raises `ValueError` naming the parameter, from `hasattr(model, "covars_")` too, which returned false. Inside `fit` the number of features is set before `covars_` is read. A `MultinomialHMM`, `PoissonHMM` or `GMMHMM` whose `n_features` is set to `None` takes it from the emission parameter; 0.3.3 raised `ValueError` (`TypeError` for `GMMHMM`). `fit` reads such an `n_features` as not set, for `GaussianHMM` and `VariationalGaussianHMM` too, where 0.3.3 raised "Unexpected number of dimensions, got 3 but expected None". A `VariationalGaussianHMM` without `n_features` takes the number of features from `means_posterior_`, where 0.3.3 raised `AttributeError`. When `fit` raises before its first M-step, `n_features` is as it was before the call unless the emission parameter gives the number the call set (`GaussianHMM` keeps the width of its `means_`, as before), and the priors of a `GMMHMM` are as passed, as after any `fit` (the row on constructor parameters after `fit`). The parameters the start drew stay as the call left them; a `MultinomialHMM` built with `n_trials=None` gets back the row totals it held (the same row). 0.3.3 kept the number of features of the refused `X` and the priors broadcast to it, so the next `fit` of a `MultinomialHMM`, `PoissonHMM`, `GMMHMM` or `VariationalGaussianHMM` on `X` of the model's width raised "Unexpected number of dimensions". Two consequences: after such a refusal, `n_features` reads as before the call, and so does what derives from it, such as the shape of a `spherical` `VariationalGaussianHMM`'s `covars_`, where 0.3.3 gave the refused width; `del model.n_features` raises `AttributeError`, while `model.n_features = 3` works as it did. In the five expectation-maximization models, `fit`, `score`, `score_samples`, `predict`, `predict_proba`, `decode` and `sample` raise `ValueError` naming the parameter for a negative entry in `startprob_`, `transmat_`, `emissionprob_`, `weights_` or `lambdas_`, and for NaN or infinity in `means_`, `covars_`, `lambdas_` or a `MultinomialHMM` `emissionprob_`. Apart from the `MultinomialHMM` rows described below, 0.3.3 scored NaN and decoded states, or raised a `ValueError` that did not name the parameter, except for two kinds of model that it could score as a finite number and that are now refused. With `implementation="scaling"`, a negative entry in `startprob_`, `transmat_` or a `CategoricalHMM` `emissionprob_` could give a finite number, computed with the negative probability. An infinite entry in the `means_` or `covars_` of a `spherical` or `diag` `GaussianHMM` or `GMMHMM` gave that state, or that mixture component, probability zero for every sample: `score`, `score_samples`, `predict`, `predict_proba` and `decode` returned finite values when the other states or components could emit every sample, and otherwise a score of minus infinity with NaN state probabilities (the underflow `ValueError` with `"scaling"`); a `full` or `tied` model raised SciPy's "array must not contain infs or NaNs". An infinite `lambdas_` entry did the same when every count of that feature in `X` was zero, and scored NaN otherwise. In a `spherical` or `diag` model, a `fit` started from an infinite mean or variance returned NaN parameters with the default `params` and priors, and with others a `transmat_` row of zeros that the next call refused, or a finite fit; `sample` drew infinite observations from an infinite mean, and from an infinite variance of a `diag` model raised `LinAlgError` with numpy 2.5.4 and drew NaN with numpy 1.26.0. A finite entry is not refused, however large. In `VariationalCategoricalHMM` and `VariationalGaussianHMM`, `score`, `score_samples`, `predict`, `predict_proba`, `decode` and `sample` raise `ValueError` naming the parameter for a negative entry, NaN or infinity in `startprob_`, `transmat_` or a `VariationalCategoricalHMM` `emissionprob_`, and for NaN in a `VariationalGaussianHMM` `means_posterior_` or `covars_`; `fit` does so for NaN or infinity in a prior or posterior, `means_posterior_` included (`+inf` in `beta_posterior_` only when `"m"` is not in `params`). `fit` also raises it for a `startprob_prior_` or `startprob_posterior_` not of shape `(n_components,)` and a `transmat_prior_` or `transmat_posterior_` not of shape `(n_components, n_components)`; with one state, a `VariationalGaussianHMM` `startprob_prior_` given as a number and a `transmat_prior_` of shape `(1,)` stay accepted, as they fit as those shapes do. 0.3.3 scored NaN or infinity and decoded states, or raised a NumPy or SciPy error that did not name the parameter, and its `fit` returned NaN parameters or a lower bound that is not finite, or raised a NumPy error. 0.3.3's `VariationalGaussianHMM` did not test those shapes: most raised an error that did not name the array, and with more than one state four fitted with the arrays of a documented prior and lower bounds, which the convergence test reads, of another one: a `startprob_prior_` of shape `(1,)` or given as a number, which the M-step broadcasts and the bound sums as stored, and a `transmat_prior_` of shape `(n_components,)`, whose entry `j` the M-step adds to column `j` and the bound reads as the prior of row `j`, or of shape `(n_components, 1)`, whose entry `i` the M-step adds to each entry of row `i` and the bound reads as a prior of one entry. Its `VariationalCategoricalHMM` tested the length of the start arrays and the shape of the transition ones, in `fit` and on prediction, as it still does: a start array of shape `(n_components, 1)` or `(n_components, n_components)` passed, and `fit` raised an error that did not name the array. A `VariationalCategoricalHMM` `startprob_prior_` or `startprob_posterior_` given as a number raised `TypeError`, in `fit` and on prediction; it now raises the length `ValueError` in both, and no returned value moves. What these models do not refuse: a prediction tests the value of no prior or posterior but `means_posterior_`, and reads no other but their shapes and, for a `VariationalCategoricalHMM` without `n_features`, the width of `emissionprob_posterior_`; `fit` does not refuse a zero entry in a prior or posterior other than `beta_posterior_` (a zero `emissionprob_prior` that `fit` draws `emissionprob_posterior_` from still raises NumPy's "alpha <= 0"), a negative `diag` or `spherical` `scale_posterior_`, nor a `beta_posterior_` of `inf` when `"m"` is in `params`, as its first M-step replaces it (the negative entries and the zero `beta_posterior_` it refuses are listed in the row "Variational priors and posteriors refused at `fit`" under "Differences from the previous release"); a prediction refuses rows of `startprob_`, `transmat_` or `emissionprob_` that do not sum to 1 and an infinite `means_posterior_` or `covars_`, as listed in the row "Variational predictions refused" under "Differences from the previous release"; a prediction uses none of the start and transition priors and posteriors: a `VariationalGaussianHMM` one does not test their shapes, so it returns 0.3.3's results with a shape `fit` refuses, and a `VariationalCategoricalHMM` one returns them for the start arrays its length test passes. Zeros stay valid, and so does a sum or an entry above 1 by no more than the sum test's tolerance. `GaussianHMM.fit` raises it too, naming the prior, at the start of the fit whatever `n_iter` is, for a `means_prior`, `means_weight`, `covars_prior` or `covars_weight` of a form the constructor does not document, among those `params` lets the M-step read (`means_prior` and `means_weight` with `"m"` or `"c"`, the others with `"c"`). A prior must broadcast, as `np.broadcast_to` does, without an added axis, to `(n_components, n_features)`; a `full` `covars_prior` to `(n_components, n_features, n_features)` and a `tied` one to `(n_features, n_features)`, symmetric as `np.allclose` tests it. `covars_weight`, and `means_weight` with `full` or `tied` and `"c"` in `params`, must be a number, which an array with one element and at most two dimensions is (three for a `full` or `tied` `covars_weight`); an array of another shape is refused even when its entries are all equal. A `tied` `covars_prior` that broadcasts to `(1, n_features, n_features)` is accepted too. 0.3.3 fitted some of these to a model its documents rule out: one `tied` covariance per state; a `full` or `tied` covariance that is not symmetric, or whose `means_weight` weighs each entry of the outer product apart; means and variances with `n_components` columns in a one-feature model; `diag` variances with an added axis, which `covars_` and `sample()` then read wrongly. Others, such as an array of equal entries where a number is documented, fitted as the number. The rest raised a NumPy `ValueError` that did not name the prior. When the model keeps its `means_` and `X` has another width, a prior of the width of `X` is now named before `X` is. A prediction does not read the priors and is unchanged. `GMMHMM.fit` raises it too, naming the prior, at the start of the fit whatever `n_iter` is, for a `full` or `tied` `covars_prior` that, broadcast to the shape of `covars_`, is not symmetric as `np.allclose` tests it, when `"c"` is in `params`. 0.3.3 fitted such a prior, of a documented shape or of one such as `(n_features,)` or, for `tied`, `(n_components, 1, n_features)`, to covariances that are not symmetric; with `full`, a later iteration could raise a `ValueError` that did not name the prior. A prior of another shape whose broadcast is symmetric is accepted as before, and a prediction is unchanged. A `full` or `tied` `GMMHMM` `covars_` holding NaN raises that it must contain only finite values, where 0.3.3 said it was not symmetric. The rows of a `MultinomialHMM` `emissionprob_` must sum to 1, as those of a `CategoricalHMM` must: 0.3.3 scored a row that does not, such as one rounded to three decimals (`[0.333, 0.333, 0.333]`), as NaN with scipy 1.18.1 and as a finite value with scipy 1.11.2, whose multinomial distribution replaces the last probability so that the row sums to 1; `fit` from such a row, `score` and `predict` now raise. A `fit` with a `weights_prior` below 1 could return such a negative entry in `weights_`; the `GMMHMM` negative mixture weights row below says when it no longer does. A `spherical` or `diag` `GaussianHMM` whose starting covariance overflows (a sample of magnitude above about 1e154) raises naming `covars_` at the start of `fit`, as `full` and `tied` already raised, without naming it; 0.3.3 returned a model whose every parameter was NaN. `score`, `score_samples`, `predict`, `predict_proba`, `decode`, `aic` and `bic` raise `ValueError` naming `X` when its number of columns is not the model's number of features (not tested for `CategoricalHMM` and `VariationalCategoricalHMM`, whose `X` holds symbols), when a symbol of those two models is negative, not a whole number or not below `n_features`, and when a `MultinomialHMM` or `PoissonHMM` count is negative or not a whole number. `fit` does so for `PoissonHMM` counts and for a `GaussianHMM` that keeps its `means_` (below), and otherwise raises the errors it raised before. 0.3.3 broadcast an `X` of one column against every feature of a `GaussianHMM`, `GMMHMM` or `VariationalGaussianHMM` of every covariance type and of a `PoissonHMM`, and an `X` of any width against a one-feature `spherical` or `diag` model of those three classes or a one-feature `PoissonHMM`, and returned scores and states; it raised a NumPy or SciPy error that did not name `X` for a one-feature `full` or `tied` model and for the other widths. It read a negative symbol from the end of `emissionprob_` (`-1` scored as the last symbol), raised `IndexError` for a symbol of `n_features` or more and for a fractional one, and SciPy's `ValueError` for a `MultinomialHMM` `X` of another width. It scored a negative or fractional count as impossible, `-inf` with `implementation="log"` and an underflow `ValueError` with `"scaling"`, and fitted a `PoissonHMM` to such counts with every rate NaN (`"log"`; the underflow error with `"scaling"`). With `"l"` in `init_params`, an `X` whose mean is negative still raises NumPy's `scale < 0` from the start of `fit`, before `X` is checked. `fit` of a `GaussianHMM` that keeps its `means_` (`"m"` not in `init_params`) refuses `X` of another width the same way, after its start: given one column against two-feature `means_`, 0.3.3 returned a fitted `diag`, `spherical` or `tied` model (a `diag` one with equal columns in `means_`) and raised SciPy's "shapes ... incompatible" for `full`; a wider `X` raised NumPy's broadcast error. `CategoricalHMM` and `VariationalCategoricalHMM` refuse a boolean `X` on prediction, as `fit` refuses it: a refusal on the dtype, not the values, because NumPy reads a boolean array as a mask over the symbols, not as the symbols 0 and 1. With as many entries as `n_features`, 0.3.3 returned one state per `True` entry and a score that is not the score of the symbols; other lengths raised `IndexError`. Boolean counts stay valid for `MultinomialHMM` on prediction (its `fit` refuses them, as it did) and for `PoissonHMM` in `fit` and on prediction. Whole numbers stored as floats stay valid counts; a `MultinomialHMM` row whose counts do not add up to `n_trials` is still scored with its own total; a `CategoricalHMM` given whole numbers stored as floats raises `IndexError` on prediction, as it did. Valid models and valid `X` give the same results. | none |
| `MultinomialHMM` | With no `emissionprob_` and `"e"` not in `init_params`, `fit` starts `emissionprob_` from `random_state`, as the other models start a parameter that is not set; 0.3.3 raised `AttributeError`. With `emissionprob_` set and `"e"` in `init_params`, `fit` logs that it is overwritten, as the other models do. The constructor, and so `clone`, no longer log the warning hmmlearn 0.2.8 added with the class. | none |
| What a prediction leaves in the model | In every model, `score`, `score_samples`, `predict`, `predict_proba`, `decode` and `sample`, and `aic` and `bic` where the model has them, check the model and write nothing to it. 0.3.3's check stored `startprob_`, `transmat_` and the emission parameter again, converted to arrays (for `GMMHMM`, a copy of `weights_`, `means_` and `covars_` on every call), set `n_features`, and for `GMMHMM` filled in the defaults of `covars_prior` and `covars_weight` and stored every prior broadcast to an array. 0.3.3's check of the variational models stored their priors and posteriors again, converted to arrays (float arrays for the emission ones of `VariationalGaussianHMM`, whose degrees of freedom stay a number when `tied`; that model's start and transition priors and posteriors were never converted), and set the missing `n_features` of a `VariationalCategoricalHMM` to the width of `emissionprob_posterior_`. A parameter is now converted when it is assigned, by the function the check used, where 0.3.3 converted it at the first check (at every check for the variational models): after `model.startprob_ = p` with `p = [0.6, 0.4]`, a later change to `p` is not read, where 0.3.3 read it until the first prediction (the next `fit` or prediction for the variational models, and always for the start and transition priors and posteriors of a `VariationalGaussianHMM`, which it never converted); the same holds for an array given to the `weights_`, `means_` or `covars_` of a `GMMHMM`, which is copied, and for an array other than float64, of integers for example, given to the means, beta, scale or degrees-of-freedom prior or posterior of a `VariationalGaussianHMM`, which the conversion to floats copies. The variational models also convert `startprob_`, `transmat_` and `emissionprob_`, which 0.3.3 never converted: a `VariationalCategoricalHMM` given `emissionprob_` as a list predicts, where 0.3.3 raised `TypeError`. A `VariationalGaussianHMM` given a start or transition posterior as a list, with `init_params` keeping it, fits; 0.3.3 raised `AttributeError`. A list that does not make an array, such as a ragged one, raises `ValueError` when it is assigned, or when a pickle holding it is loaded, not at the first prediction. A model pickled with a parameter as a list, as 0.3.3 pickles a model built by hand and never checked, loads with it as an array. After a prediction on a model built by hand, `n_features` is not set (it stays `None` for a `CategoricalHMM` or `VariationalCategoricalHMM` built without it), and `get_params()` shows the `GMMHMM` priors as they were given; a prior that does not broadcast to its shape is still refused on prediction. A `fit` after a prediction is the `fit` without it. A fitted `GaussianHMM` given `means_` and `covars_` of another width raises "Unexpected number of dimensions" in `fit` on `X` of that width; 0.3.3 fitted it after a prediction, which had set `n_features`. A `CategoricalHMM` or `VariationalCategoricalHMM` built without `n_features`, with `"e"` not in `init_params`, takes the number of symbols in `fit` from its `emissionprob_` (`emissionprob_posterior_`), with or without a `score` before it, as 0.3.3 did after a prediction. An `X` that shows fewer symbols fits, where 0.3.3 raised without a prediction that `emissionprob_` must have the shape of the symbols seen; a larger symbol raises, naming it. With `"e"` in `init_params` that `CategoricalHMM` starts as many symbols as `X` shows, where after a prediction 0.3.3 kept the number of symbols of the `emissionprob_` it replaced. A `VariationalCategoricalHMM` built without `n_features`, with `"e"` in `init_params`, also starts as many symbols as `X` shows after a `score`, where 0.3.3 started as many as the `emissionprob_posterior_` it replaced. `get_stationary_distribution()` returns its value for a `transmat_` given as a list before any prediction; 0.3.3 raised `AttributeError` until one. Once a `means_` of a valid shape is set on a `GaussianHMM`, its width gives the number of features to `aic`, `bic` and a `spherical` `covars_`, before any prediction too; 0.3.3 used an `n_features` left from an earlier fit until the first prediction replaced it, so its first `aic` could differ from the next. `sample()` without `random_state` advances a `RandomState` instance given as `random_state`; with an int seed it draws the same sample at each call (the row on constructor parameters after `fit`). Predictions give the same results. | none |
| Log-determinant | The `full` and `tied` log-densities take the log of the Cholesky factor's diagonal in place on a contiguous copy (`numpy.log(d, out=d)`), not of the strided diagonal. On a CPU with AVX-512, numpy before 2.0.2 has two float64 `log` loops, a vector loop and a scalar one. It gives a strided input the scalar loop when the output starts after the input's start but no more than one stride times the input's length past it, whether or not the two overlap, so hmmlearn 0.3.3 gets one loop or the other by where the allocator places the output. The two loops are different code, so their last bits can differ, and 0.3.3 could then refit one model to different last bits in one process; no run has reproduced such a refit. When the output is the input itself, both AVX-512 loops numpy before 2.0.2 dispatches to take the vector loop whatever the allocator, so this package always gets it there, and its last bits can differ from 0.3.3's. With AVX-512 and numpy 2.0.2 or later, the strided diagonal and the copy both get the vector loop; without AVX-512, both get the scalar one. The check below shows no change in either case, for the versions it names. The boundary and the loop choice were read in the float64 `log` loops of the Linux x86_64 wheels: numpy 1.26.0 and 2.0.1 measure a strided input one stride past its last element, numpy 2.0.2, 2.1.0 and 2.5.4 up to it. `scripts/probe_log_loops.py` shows whether a machine has the two loops. In both cells of `scripts/ci_bit_equality.sh`, on Linux x86_64 CPUs with AVX-512 (`avx512f`) and Python 3.12.16, it found that with numpy 1.26.0 some of its seeded values get a log from the strided input, output right after it, that differs as bytes from the log in place; none do once numpy's AVX-512 targets are turned off, and none with numpy 2.5.4 with them on. | none |
| Covariances without means | A `GaussianHMM` with `"c"` but not `"m"` in `params` accumulates the state mass it needs, which 0.3.3 did not. With the default `covars_weight=1` and `means_weight=0`, variances (`covars_prior` + the posterior-weighted sum of squares) / 1e-5, for `spherical` averaged over the features: a division by the 1e-5 floor with no posterior mass. For `full` and `tied`, infinite covariances after the first M-step and `ValueError` from the second iteration, when `covars_weight` is at most `n_features`. `scripts/probe_covariance_only_fit.py` checks each clause on hmmlearn 0.3.3 built from its tag (Python 3.12.3, one thread; numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.8.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0). Other changes to a fit without an option include the log-determinant above, and the k-means start, the `GMMHMM` start from a small cluster, the `PoissonHMM` priors, the `GaussianHMM` state without posterior mass, the `GMMHMM` covariance without posterior mass, the `GMMHMM` negative mixture weights, the `VariationalGaussianHMM` `full`, `diag` and `spherical` covariances with kept means, `n_iter`, `tol` and `verbose` after construction, constructor parameters after `fit` and copies taken during `fit` below. | none |
| k-means start | Where a start comes from k-means (the `means_` of a `GaussianHMM` with `"m"` in `init_params` or no `means_`; the `means_` of a `GMMHMM`; for a `VariationalGaussianHMM`, `means_posterior_` and `beta_posterior_` under `"m"` and `dof_posterior_` and `scale_posterior_` under `"c"`), scikit-learn's `KMeans` runs inside `threadpoolctl.threadpool_limits(limits=1)`. Its options are 0.3.3's (`n_init=10`) unless `kmeans_params` (below) gives others. Its Lloyd iterations add per-thread partial sums, so with two or more threads 0.3.3's start can depend on the number of threads, and from three threads on, on the order in which they finish. With a fixed `random_state`, this package's start is the one-thread start at every thread count; at one thread it is the start 0.3.3 computes, and the check below compares the two. For a `GMMHMM`, one limit holds every k-means call of the start and the steps between them: where a cluster has fewer samples than `n_mix`, the covariance of `X` (plus `min_covar` on the diagonal) that the cluster's means are drawn with is computed under the limit too, and under `"c"`, `covars_` starts from that covariance. The limit covers the thread pools threadpoolctl controls (OpenBLAS, MKL, BLIS, FlexiBLAS and the OpenMP runtimes); a library outside that list keeps its own threads. The limits in force before are restored once the start's k-means calls are done, when one fit runs at a time; OpenBLAS's limit applies to the whole process, so fits run at once from several Python threads can leave it changed, or leave part of a start unlimited. `src/hmmcraft/tests/test_kmeans_start.py` compares the start of the three classes, every covariance type, at two and four threads with one, on its synthetic data (`RandomState(0)`, 1200 samples, two features, `random_state=0`), with the thread variables at 1 and unset (Python 3.12.3, Linux x86_64; numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.8.0 and 3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0 and 3.5.0). | none |
| `GMMHMM` start from a small cluster | Where the k-means of a `GMMHMM` start gives a state fewer samples than `n_mix`, that state's means are drawn around the mean of the cluster centres, with the covariance of `X` plus `min_covar` on the diagonal, from `random_state`. 0.3.3 drew them from numpy's global generator, so a fixed `random_state` did not fix the start. One generator serves the whole start, so two such states get different means. The k-means calls get `random_state` as passed, so a start without such a state is unchanged. With a `RandomState` instance, the draw advances it: the k-means of the states after the drawn one, and the instance's position after `fit`, change. With `random_state=None`, the default, the means are drawn from numpy's global generator as in 0.3.3. A fit given a `random_state` no longer moves numpy's global generator. `test_gmm_hmm_new.py` fits a start on `RandomState(3)` data, 40 samples of two features with one row moved far from the others, `n_mix=2`, `random_state=0`, after two different `np.random.seed` calls, and compares the means byte for byte (Python 3.12.3, Linux x86_64, one thread; numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0). | none |
| `PoissonHMM` priors | With a non-zero `lambdas_prior` (`alpha`) or `lambdas_weight` (`beta`), the M-step sets the rates of each state to `(alpha + s) / (beta + n)`, the mean of the gamma posterior, where `n` is the expected number of samples in that state and `s` the sum of the counts weighted by the state's posterior probabilities. 0.3.3 computed `(alpha + N * s / n) / (beta + N)` with `N` the number of all samples, so it weighed the prior against the whole data in every state, whatever the state's share. Fits with a non-zero prior and more than one state change; with one state the two expressions agree up to rounding. A state with no expected samples takes `alpha / beta`, infinite when `lambdas_weight` is zero (a fit that ends with it raises, see the row "Parameters not finite after the last M-step"), where 0.3.3 gave NaN. With both parameters zero, the default, the update is 0.3.3's expression, kept as written. A one-dimensional `lambdas_prior` or `lambdas_weight` with `n_components` entries, the shape the docstring gives, holds one entry per state: the M-step reads it as a column. 0.3.3 added it to statistics of shape `(n_components, n_features)` as numpy broadcasts it, along the features. With more than one state, when the number of features equalled the number of states, entry `i` went to feature `i` of every state; with one feature `fit` returned a `lambdas_` of shape `(n_components, n_components)`, which `score` refused; with any other number of features `fit` raised a `ValueError` that named neither parameter. So a fit whose prior has `n_components` entries that are not all equal changes when `n_features` equals `n_components`, and with another number of features `fit` returns a model where 0.3.3 gave none. Equal entries give what the same number gives. Zeros in that shape set no prior, like the default. A number, and an array of any other shape that broadcasts to `(n_components, n_features)` without an added axis, enter the update as numpy broadcasts them, as in 0.3.3: a column of shape `(n_components, 1)` is one entry per state, and a one-dimensional array of another length is read along the features. The docstring no longer says that `None` selects a method-of-moments prior: 0.3.3 raised `TypeError` for it in the first M-step, and `fit` now refuses it with the other values the row "Priors refused at `fit`" under "Differences from the previous release" lists. | none |
| `GaussianHMM` state without posterior mass | In an M-step that updates the means with no prior weight on them (`means_weight` 0, the default), a state whose posterior probabilities sum to exactly zero has zero for both terms of its mean update. 0.3.3 divided them: the mean became NaN with a `RuntimeWarning`, and with `"c"` in `params` so did the state's covariance (for `tied`, the shared matrix); from the next iteration every parameter of a `spherical` or `diag` model was NaN, and a `full` or `tied` fit raised `ValueError`. This package does not perform that division: the state keeps the mean it had and, when the covariances are updated, its covariance (for `spherical`, the variance `covars_` reported for it); a `tied` covariance is computed from the states that have mass. `covars_floor`, when set, applies to a kept covariance too. The rule is the 0 / 0 and nothing wider. With an array `means_weight` it applies entry by entry. A state with any mass above zero, however small, is updated by the same division as in 0.3.3. Under a `means_weight` above zero a state without mass takes `means_prior`, as in 0.3.3, and its covariance is what the update gives. With `"c"` but not `"m"` in `params` no mean is divided, and the covariance of a state without mass is what the update gives: `covars_prior` over the 1e-5 floor (or over `covars_weight - 1` when that is larger) for `spherical` and `diag`, and for `full` with `covars_weight` at most `n_features` a division by zero. The start update is unchanged. With `"t"` in `params` and the default `transmat_prior`, a state that no expected transition leaves keeps the `transmat_` row it had (see the row "State without expected counts" above); 0.3.3 set that row to zeros, and prediction then raised `ValueError` naming the row sums. In the comparison with hmmlearn 0.3.3 below every result keeps its bytes (see its result); the check against the previous release has `GaussianHMM` fits with a state without posterior mass, which that comparison leaves out; `src/hmmcraft/tests/test_gaussian_hmm.py` tests the rule. | none |
| `GMMHMM` covariance without posterior mass | The M-step computes each covariance as a numerator over a denominator: one pair per mixture component for `spherical` and `full`, per component and feature for `diag`, per state for `tied`. With `covars_prior` and `covars_weight` at their defaults the `diag`, `full` and `tied` denominators come to the posterior mass (of the component; for `tied`, of the state) and the `spherical` one to `n_features * (mass + 1) - n_mix`; the numerator of a component or state without mass is zero. Where numerator and denominator are both exactly zero, 0.3.3 divided them: the covariance became NaN with a `RuntimeWarning`, and from the next iteration a `full` or `tied` fit raised `ValueError` and a `spherical` or `diag` fit returned NaN parameters. This package does not perform that division: the covariance keeps the value it had (a `spherical` variance; a `diag` variance, entry by entry; a `full` matrix, or the matrix of a `tied` state, when every entry of it is 0 / 0). So, at the default priors, a `diag` or `full` component that gets no posterior mass in a state that has some keeps its covariance, a `spherical` one does when `n_mix` equals the number of features, and a state without mass keeps its covariances when only they are updated. The means are updated as in 0.3.3, and the weights too apart from the clip of the row below: under the default `weights_prior` such a component's weight becomes 0, and the mean of a component whose weight is 0 becomes 0, so it emits nothing from then on. The rule is the 0 / 0 and nothing wider, and these results are 0.3.3's. A `spherical` component without mass gets a variance of 0 when `n_mix` differs from the number of features: its denominator is not zero. When the means are updated, a component without mass whose weight is not zero (the weights are not updated, or `weights_prior` is above 1, or it is below 1 and no component of the state has more mass than 1 minus its prior) gets a NaN mean and with it a NaN covariance, and so does every component of a state without mass, whose weights are NaN under the default `weights_prior`. A zero denominator under a numerator that is not zero is a division by zero and gives an infinite covariance: a mass above zero so small that adding 1 to it gives 1 (the `diag` and `full` denominators add 1 to the mass before the prior's terms take it away), or a `covars_prior`, `covars_weight` or `means_weight` that leaves a term in the numerator. A fit that ends with one of these NaN or infinite values raises (the row "Parameters not finite after the last M-step"). A `tied` model with a component without mass in a state that has some needed no change: its matrix is finite in 0.3.3 too. In the comparison with hmmlearn 0.3.3 below every result keeps its bytes (see its result); the check against the previous release has `GMMHMM` fits with a mixture component without posterior mass and with a state without it, which that comparison leaves out; `src/hmmcraft/tests/test_gmm_hmm_new.py` tests the rule. | none |
| `GMMHMM` negative mixture weights | The M-step sets each mixture weight to a numerator over the total of its state: the component's posterior mass plus `weights_prior` minus 1, over the state's mass plus the sum of `weights_prior - 1` over its components. With a `weights_prior` below 1, a component whose mass is less than 1 minus its prior has a negative numerator. 0.3.3 divided it as it is: the weight is negative when the total is positive, and when the total is negative the weights of the components with a positive numerator are. A `fit` whose last iteration did that returned the negative weight; otherwise the next iteration took the logarithm of the negative weight, after which a `spherical` or `diag` fit returned NaN parameters and a `full` or `tied` fit raised `ValueError`. A component without posterior mass and with a `weights_prior` below 1 has a negative numerator, so its weight was not 0 and, when the means were updated with `means_weight` 0, its mean was already NaN in the same M-step: the mean's 0 / 0 is replaced by 0 only for a weight of 0. In this package, in a row of the update with a numerator below zero and one above zero, the numerators below zero become 0 and the row is divided by the sum of the others, as the start and transition updates and the `CategoricalHMM` emission update do: the weights of that state are not negative and sum to 1. A component whose weight became 0 emits nothing and gets no posterior mass in the next iteration. While another component of that state keeps a numerator above zero, its weight stays 0, its mean becomes 0 when the means are updated with `means_weight` 0, and its covariance follows the row above; when none does, as when the state loses its mass, the row is divided as in 0.3.3 (below). Every other row is 0.3.3's division, to the bit: a row with no negative numerator, which is every row under a `weights_prior` of 1 or more, and a row with no numerator above zero, which has nothing left to divide by. Of the latter, numerators that are all negative over a negative total give weights that are positive and sum to 1, as in 0.3.3: those of a state without posterior mass are proportional to `1 - weights_prior`; numerators that are all zero give NaN, as in 0.3.3 (a state without mass under the default `weights_prior`), and a fit that ends with them raises (the row below). The clip changes the weights and nothing else: a fit that goes on after it can still meet what the rows above describe, an infinite covariance from a division by zero or a `transmat_` row of zeros, which a `transmat_prior` below 1 can give a state; with the default `transmat_prior`, a state that no expected transition leaves keeps the `transmat_` row it had (see the row "State without expected counts" above). A model with a weight of 0 reports "divide by zero encountered in log" at every E-step in numpy's default error state. The comparison with hmmlearn 0.3.3 below has no fit in which a numerator of the weight update is negative (its `GMMHMM` fits there use a `weights_prior` of 1 or 7), so every result keeps its bytes (see its result); the check against the previous release has such fits, which that comparison leaves out; `src/hmmcraft/tests/test_gmm_hmm_new.py` tests the rule. | none |
| Parameters not finite after the last M-step | After each M-step `fit` reads the parameters that M-step updated, those whose letter is in `params` (for the variational models, their posterior parameters too), and when one of them holds NaN or an infinity after the last M-step it raises `NumericalError`, a `ValueError`, once its loop has ended. 0.3.3 returned the model with that value. No fitted value changes: a fit whose parameters are finite after its last M-step returns as before, whatever its earlier iterations (a variance can overflow to infinity in one M-step and be finite after the next), and the read is a comparison that sets no floating-point flag. The message names the parameter that was first not finite, in the order the M-step computes them, since the M-steps last left every parameter finite, with that iteration, and, when a later M-step left one too, the first parameter not finite after the last M-step. When the E-step that ran before the M-step it names, in the same iteration, gave a sequence a log-probability of minus infinity, the message adds a sentence naming that iteration and the index of the first such sequence. When `fit` raises, the model holds what the loop left: the parameters of the last M-step, NaN or infinite values included, `monitor_.history` with one value per iteration, and every warning and log record of those iterations has been emitted. An error raised before the loop ends is raised as before (under `np.errstate(all="raise")` a 0 / 0 in an M-step is the `FloatingPointError` of that M-step), but for one case: when an E-step raises `ValueError` after the M-step before it left a parameter that is not finite, such as SciPy's error for a `full` or `tied` covariance or mean that is not finite, `fit` raises the `NumericalError` described here, which names that E-step's iteration as where the fit ended and has the E-step's error as its `__cause__`; 0.3.3 raised the E-step's error. A `transmat_` row of zeros, which a `transmat_prior` below 1 can still give a state, is finite, and `fit` does not raise for it; with a `transmat_prior` of at most 1 in every entry, a state that no expected transition leaves keeps the row it had instead of taking such a row (see the row "State without expected counts" above). A parameter `params` leaves out is not read, nor one the M-step of a subclass never assigns. With a `startprob_prior` below 1 the start update sets to zero each state whose start probability is 0 and each state in which no more sequences are expected to start than 1 minus its prior, and divides 0 by 0 when that is every state; when `startprob_` is named and the prior has an entry below 1, the message adds a sentence saying so. For example, a two-state `CategoricalHMM` with `startprob_prior=0.2`, `params="st"`, `n_iter=3`, `startprob_` `[0.6, 0.4]`, `transmat_` `[[0.7, 0.3], [0.4, 0.6]]` and `emissionprob_` `[[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]]`, fitted on the symbols `1, 0, 2, 1, 2, 0`, returned NaN start probabilities in 0.3.3 and raises here naming `startprob_` and iteration 1. In the comparison with hmmlearn 0.3.3 below no fit ends with a parameter that is not finite, so every result keeps its bytes (see its result); the check against the previous release has such fits, which that comparison leaves out; `src/hmmcraft/tests/test_base.py` tests the rule. | none |
| Underflow with `implementation="scaling"` | A sequence whose scaled forward pass underflows, because the probabilities of one of its samples sum to less than 1e-300 over the states, is computed with the log functions: in `score`, `score_samples`, `predict_proba` (either `filtered`), `aic`, `bic`, `decode` and `predict` with `algorithm="map"`, and in each iteration of `fit`, for every model class. 0.3.3 raised `ValueError` ("forward pass failed with underflow"). The result for that sequence, and in `fit` its statistics, are those of `implementation="log"`; the other sequences are computed as before. One warning is logged (logger `hmmcraft.base`) per call and per iteration of `fit` in which a sequence was computed this way, `decode(algorithm="map")` included. When the log functions give the sequence a log-probability of minus infinity, a sequence of probability zero, the `NumericalError` raised, a `ValueError`, says so: its message starts "forward pass failed with underflow", as 0.3.3's does, and goes on "a sequence has probability zero under the model", then gives the index of the first such sequence among the sequences of `X` and its log-probability of -inf, where 0.3.3's advised `implementation="log"`, which gives that sequence the same minus infinity. When they give NaN, 0.3.3's error is raised as it was. A subclass that overrides `_accumulate_sufficient_statistics` receives the log-space `lattice`, `fwdlattice` and `bwdlattice` for such a sequence while `implementation` is `"scaling"`. Calls that returned give the same results. | none |
| Sequence of probability zero | For a sequence the model gives probability zero (a log-probability of minus infinity, as for one that needs a transition or an emission of probability zero), `decode`, `predict`, `score_samples` and `predict_proba` log one warning per call (logger `hmmcraft.base`) giving how many sequences of how many have probability zero and the index of the first; `score`, `aic`, `bic` and `fit` log none; `fit` names the first such sequence in its error when the parameters it leaves are not finite. The values are 0.3.3's: a score of minus infinity, NaN posteriors with numpy's `RuntimeWarning`, Viterbi states that no state sequence of the model produces with a log-probability of minus infinity, MAP states taken from the NaN posteriors with a NaN log-probability. `decode` and `predict` with Viterbi log under either implementation; with `"scaling"` the other calls raise (the row above). A NaN log-probability logs nothing. 0.3.3 logged nothing. `predict_proba` with `filtered=True` logs the same warning; its rows are NaN from the first sample at which the samples so far have probability zero, and with `"scaling"` it raises as the other calls do. A subclass that overrides the private `_decode_map` receives `X` and `lengths` of every sequence in one call, where 0.3.3 called it once per sequence with that sequence alone, and MAP `decode` calls `score_samples` once with `lengths`. | none |
| `MultinomialHMM` rows off 1 with newer scipy | scipy 1.18.1's `multinomial` refuses a float64 `p` whose sum is further from 1 than 10 times float64's epsilon (about 2.2e-15): its log-probability is NaN and its sampler raises `ValueError`. scipy 1.11.2 had no such test; it replaced the last entry of `p` by 1 minus the others, unless that came within 1e-15 of 0. The model's check accepts an `emissionprob_` row whose sum is within about 1e-5 of 1, so a row such as `[1/3 + 1e-9, 1/3, 1/3]` scores, decodes and samples with scipy 1.11.2, while 0.3.3 with scipy 1.18.1 gives that state NaN log-probabilities, decodes differently and raises in `sample`. In this package a float64 `emissionprob_` row of finite entries, none negative, whose sum is further from 1 than scipy 1.18.1 allows reaches scipy with its last entry set to 1 minus the others, when that is above 1e-15: the entry scipy 1.11.2 computes itself. With scipy 1.18.1 such a model scores, decodes, fits and samples as with scipy 1.11.2. With scipy 1.11.2 nothing changes: scipy computes the same entry from the same other entries. Every other row reaches scipy with the same bytes as before, and `emissionprob_` keeps the values it was given. These stay as before with scipy 1.18.1, NaN or an error: float16 and float32 rows whose sum is further from 1 than scipy's tolerance for them (about 1.2e-6) and within about 1e-5; long double rows whose sum in float64 is not exactly 1; a float64 array in non-native byte order or of an `ndarray` subclass; an `object` array; a row with a NaN, an infinite or a negative entry; a row whose other entries leave 1e-15 or less for the last. scipy 1.17.1 stands between the two: it replaces the last entry of a row whose sum is further from 1 than scipy's tolerance for the row's dtype, whatever is left for it, and warns once per call (`FutureWarning`) that such a row will give NaN from scipy 1.18.0. With scipy 1.17.1 the values of a row this package sets are those of 0.3.3, and scipy gives no warning for it when it then sums to 1 within scipy's tolerance for the row's dtype, where 0.3.3 brings the warning. A table with a row that reaches scipy as it was given and off 1 is scored by one scipy call per state, as 0.3.3 scores every table, and in `fit` one sequence at a time, so each row that reaches scipy as it was given brings the warning as many times as with 0.3.3. | none |
| `GMMHMM` `aic` and `bic` | The weights of each state sum to 1, so a `GMMHMM` has `n_components * (n_mix - 1)` free weights, and `aic` and `bic` count that many. 0.3.3 counted `n_mix - 1`, the free weights of one state. With more than one state and more than one component, `aic` is higher than 0.3.3's by `2 * (n_components - 1) * (n_mix - 1)` and `bic` by `(n_components - 1) * (n_mix - 1) * log(n_samples)`; no fit, score, decode or sample changes. The warning `fit` logs when `X` holds fewer values than the free scalars it fits counts the same weights when `"w"` is in `params`, the default: it now appears for an `X` of up to `(n_components - 1) * (n_mix - 1)` more values. | none |
| `n_iter`, `tol` and `verbose` after construction | `fit` gives the convergence monitor the constructor built the `n_iter`, `tol` and `verbose` the model holds when its iterations start, so values set with `set_params` or by assignment, as scikit-learn's `clone` followed by `set_params` does in a parameter search, are used: a larger `n_iter` runs more iterations, `tol` decides when the fit stops, `verbose` prints the iterations. 0.3.3's monitor kept the constructor's values: a fit stopped at the constructor's `n_iter` (or at a smaller one set later), on the constructor's `tol`, and printed as the constructor's `verbose` said; such fits change. After a fit stopped by a smaller `n_iter` set later, the fitted values are 0.3.3's, `monitor_.n_iter` is that value and `monitor_.converged` is true, where 0.3.3 kept the constructor's `n_iter` and gave false. A model given these values only through its constructor fits as before. A monitor assigned to `monitor_` is used as it is, whatever these parameters say, as before. A value set directly on the monitor the constructor built, such as `monitor_.n_iter`, is replaced by the model's at the next fit, where 0.3.3 used it; to keep values of its own, a caller assigns a new monitor to `monitor_`. A model unpickled from an earlier version keeps the monitor it was pickled with: `set_params` of these three does not reach it, and its refits are as before; a `clone()` of it does. A refused `fit` leaves the monitor as it was. | none |
| Variational point estimates | `fit` of a variational model sets the point estimates a prediction reads that are not set and that no M-step of the call will set: `startprob_`, `transmat_`, for `VariationalCategoricalHMM` `emissionprob_`, and for `VariationalGaussianHMM` the covariances `covars_` returns. That is each one whose letter (`"s"`, `"t"`, `"e"`, `"c"`) is not in `params`, and all of them when `n_iter` is less than 1. They come from the posteriors the fit starts with, by the expressions of the M-step: the posterior over its total, each row over its own for `transmat_` and `emissionprob_`, and `scale_posterior_` over `dof_posterior_`. 0.3.3 set them in the M-step alone, each under its letter. Without `"s"`, every prediction raised `NotFittedError`; without `"t"`, `fit` raised `AttributeError` in its first iteration, or every prediction did after a fit of one iteration; a `VariationalCategoricalHMM` without `"e"` raised `AttributeError` in every prediction; after `n_iter=0` every prediction raised `NotFittedError`, where a `GaussianHMM` predicts from its start; and a `VariationalGaussianHMM` whose covariance priors and posteriors were assigned (`"c"` not in `init_params`) and whose `covars_` was not, fitted without `"c"`, raised `AttributeError` in every prediction. An estimate that is already set, by an earlier `fit` or by assignment, is kept: a model fitted with every letter and fitted again with one left out predicts with the earlier value of that estimate, as in 0.3.3, also when the second fit drew its posterior again. Nothing else is written: a fit that returned keeps its posteriors, `monitor_.history` and every other array, and a fit with every letter in `params` and at least one iteration computes nothing more. After `n_iter=0`, `monitor_.iter` is 0, `monitor_.history` is empty and `state_occupancy_` is not set, as for the other models. The estimates are computed with no floating-point report: a kept posterior whose total is zero gives NaN, which every prediction refuses, naming the attribute. The covariance update of a model that keeps its means (`"c"` without `"m"`) is 0.3.3's, but for the `full`, `diag` and `spherical` scales of the row below. | none |
| `VariationalGaussianHMM` `full`, `diag` and `spherical` covariances with kept means | With `"c"` but not `"m"` in `params`, the M-step keeps `means_posterior_` and `beta_posterior_` and computes each state's `scale_posterior_` as 0.3.3 does. For `full`: `scale_prior_`, plus the posterior-weighted sum of the samples' outer products, plus `beta_prior_` times the outer product of `means_prior_`, minus `beta_posterior_` times the outer product of `means_posterior_`. For `diag`, the same, feature by feature, with squares in place of outer products; for `spherical`, `scale_prior_` plus the mean over the features of what `diag` adds. The last term completes a square only with the mean and the `beta_posterior_` that the same M-step would have set; with kept ones a `full` matrix can have a negative eigenvalue, and a `diag` or `spherical` scale an entry that is zero or negative. 0.3.3 stored it. A `full` fit that ended there returned covariances that every prediction refuses (`ValueError`, "'covars' must be symmetric, positive-definite"), and a fit that went on returned NaN parameters that every prediction refuses too. A `diag` or `spherical` fit that ended there returned variances that are not positive, with a `score` that could be finite or `-inf`, and one that went on could return NaN parameters and a NaN `score`. This package tests each state's new scale, for `full`, `diag` and `spherical` covariances without `"m"` only; a fit with `"m"` in `params` and a `tied` fit run no test. A `full` matrix is unusable when the density a prediction computes cannot factor the covariance (the matrix over `dof_posterior_`) and, as well, the determinant of the matrix is zero or negative: the likelihood of the next E-step takes the log-determinant of the matrix's inverse, and such a matrix has no inverse or one whose determinant is negative. The sign of the determinant is counted on the matrix itself, by Gaussian elimination with row exchanges in double precision, with no inverse and no library routine, so it does not depend on the linear-algebra library numpy is built with: `numpy.linalg.inv` of `[[-0.25, 0], [0, 2e-320]]` has entries that are not finite on Linux x86_64 with numpy 1.26.0 and 2.5.4 (Python 3.12.3, the OpenBLAS of their wheels), and that matrix is unusable. For a matrix that is singular to within rounding, the sign is the one the elimination's rounding gives. A matrix whose elimination overflows is kept, and so is a matrix that fails one of the two tests only. A `diag` or `spherical` scale stands for a diagonal matrix (for `spherical`, the state's scale at every feature), and its test compares the entries, with no floating-point arithmetic: a state's scale is unusable when its entries are finite and one of them is zero, or an odd count of them is negative, since the matrix then has no inverse or one whose determinant is negative. A `spherical` scale is thus unusable when it is zero, or negative with an odd `n_features`. A state whose entries are not all finite is left to `fit`'s own test. When a state's scale is unusable, every state of that M-step gets `scale_prior_`, plus the posterior-weighted scatter of the samples about its kept mean, plus `beta_prior_` times the outer product of the kept mean minus `means_prior_`; `diag` takes the diagonal of that matrix, and `spherical` adds to its prior the mean over the features of what `diag` adds. For `full`, with `means_posterior_` and `beta_posterior_` held, that is the scale that maximises the variational lower bound, for every state. Each of the three equals 0.3.3's expression when the kept mean and `beta_posterior_` are those the mean update gives. `dof_posterior_` is updated as before. An M-step with no unusable scale keeps 0.3.3's scales and covariances, to the bit, so a fit without one keeps its bytes. The tests report nothing in any numpy error state; a `full`, `diag` or `spherical` scale is replaced after 0.3.3's lines have run, division included, with every report off, so such an M-step reports what those lines report. This does not fix every such fit. A `diag` state with an even count of negative entries and no zero, or a negative `spherical` scale with an even `n_features`, is kept: its matrix has a positive determinant and the next E-step uses it. A fit that keeps one, at its last M-step or an earlier one, can still return variances that are not positive, or raise in `fit` or in `score`. For example, with `X = numpy.random.RandomState(12).normal(size=(40, 3))`, a `full` model of two states with `random_state=2` and `params="stc"`: in 0.3.3 `score` raises after a fit with `n_iter=1` or `n_iter=5`; here both fit and score. With `X = numpy.random.RandomState(0).normal(size=(40, 3)) + 3.0`, a model of two states with `random_state=2`, `params="stc"` and `n_iter=5`: in 0.3.3 the `diag` and the `spherical` fit return a model whose `score` is NaN; here both fit, and the score is finite. With `RandomState(48)` in place of `RandomState(0)` and `n_iter=1`, the `diag` model's M-step gives a state two negative entries: they are kept, and the fit returns 0.3.3's arrays and score, negative variances included (Python 3.12.3, one thread; numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0). The comparison with hmmlearn 0.3.3 below has no variational fit with `"c"` but not `"m"` in `params`, so every result keeps its bytes (see its result); the check against the previous release has such fits for each of the three covariance types, which that comparison leaves out; `src/hmmcraft/tests/test_variational_gaussian.py` tests the rule. | none |
| Constructor parameters after `fit` | `fit` leaves `random_state`, `n_trials` and the `GMMHMM` priors as they were passed, as scikit-learn expects of an estimator, and keeps apart what it computes from them; 0.3.3 wrote them back. `random_state`: `CategoricalHMM`, `MultinomialHMM` and `PoissonHMM` stored the generator of their emission draw in `random_state`. With an int seed, the start and transition draw and the emission draw each use a new `RandomState(seed)`, in 0.3.3 and here, so the first fit of a model is unchanged. 0.3.3 then held the generator, advanced by the emission draw: a second `fit` on the object, a `fit` after one refused past its start, and the `fit` of a `clone`, a copy or an unpickled copy of a fitted model started from other draws, and `sample()` without `random_state` continued the stream. With an int seed, every draw of such a `fit` now comes from a new `RandomState(seed)`, as in a first fit (on the first fit's `X`, with every letter in `init_params` and nothing else changed, it starts from the same values), and `sample()` without `random_state` draws from a new `RandomState(seed)` at each call, the same sample every time, as the other four classes do; such fits and samples change. With `random_state=None` these classes stored numpy's global generator: fits and samples on the object are unchanged, and a clone or a pickle of a fitted model now holds `None` and draws from the global generator, where it held a copy of that generator's state. A `RandomState` instance is used and advanced as before. A subclass that reads `self.random_state` as a generator after the start gets the value passed. A model unpickled from an earlier version holds the generator and behaves as one given that instance. `n_trials`: with `n_trials=None`, `MultinomialHMM.fit` takes each row's total from `X` at every call and keeps the totals for `sample()`; `n_trials` stays `None`. 0.3.3 stored the totals of the first `X` in `n_trials` and compared every later `X` with them: a second `fit`, or the `fit` of a `clone`, on rows with other totals or on another number of rows raised `ValueError` and now fits. A `fit` refused before its first M-step puts back the totals the model held; a model that held none holds none, as a new model, so its predictions and `sample` after it raise "n_trials must be set" until a `fit` returns or `n_trials` is set, where 0.3.3 kept the refused `X`'s totals in `n_trials` and scored and sampled with them. A model unpickled from an earlier version holds the totals in `n_trials` and behaves as one given that array. `GMMHMM` priors: 0.3.3's `fit` replaced `weights_prior`, `means_prior`, `means_weight`, `covars_prior` and `covars_weight` by arrays broadcast to the shapes its M-step reads, a `None` covariance prior by the default of the covariance type, and a later `fit` read those arrays. `fit` now broadcasts them for its own use at each call, and `get_params()` returns them as passed, so a `clone` of a fitted model given another `n_components` or `n_mix` fits, where 0.3.3 raised a broadcast `ValueError`. The defaults depend on `covariance_type`, `n_mix` and the number of features (`covars_prior`: 0 with `full` or `tied`, -1.5 with `diag`, `-(n_mix + 2) / 2` with `spherical`; `covars_weight`: `-(n_features + 2)` with `full`, `-(n_mix + n_features + 1)` with `tied`, 0 otherwise), and each `fit` takes them from the model as it is then. After `covariance_type` or `n_mix` was changed on a fitted model, 0.3.3's next `fit` read the arrays of the one before where they broadcast to the new shapes, and raised otherwise: a `tied` model with as many mixture components as states, refitted as `full`, kept the `tied` `covars_weight`, where a new `full` model takes `-(n_features + 2)`. That `fit` now reads the priors a new model given the same parameters reads, so on the same `X`, with an int `random_state` and every letter in `init_params`, it starts from the values that new model starts from and reads the same priors; such fits change. After a `fit` refused on `X` of another width the priors are as passed, and the next `fit` takes the defaults for the width of its own `X`. A subclass that reads a prior in a hook gets the value passed. A model unpickled from an earlier version holds the arrays and fits as one given them. `fit` still sets `n_features`, and writes no other constructor parameter. | none |
| Copies taken during `fit` | While `fit` runs its E-step, the model holds five private attributes that 0.3.3 does not have: `_estep_values` (the sequence being computed, and what `GMMHMM` keeps of its densities), `_estep_factors` (the covariance factors of a `GaussianHMM` or `GMMHMM` with `full` or `tied` covariances), `_accumulate_as_log` (set for a sequence that falls back to the log functions under `"scaling"`), `_estep_xi_sum` (a sequence's transition counts, computed on several threads) and `_estep_zero` (the indices of the sequences the E-step gives a log-probability of minus infinity). A pickle, `copy.copy` or `copy.deepcopy` of the model taken meanwhile, from a method a subclass replaces or from another thread, leaves them out, as a copy of a 0.3.3 model holds none, and a pickle that holds them, as hmm-craft 0.5.0 could write, loads without them. Such a copy held the training sequence. Loaded, a `GaussianHMM` scored with the factors of its covariances as they were copied, also after `covars_` was changed in place; the next fit on one thread used the copied transition counts for its first sequence of more than one sample; and with `_accumulate_as_log` every sequence of the next `"scaling"` fit was accumulated with the log statistics, which changed the fit or made it raise. These fits and scores change, to those of a new model given the same parameters. A model pickled or copied outside the E-step holds what it held before. | none |
| `state_occupancy_` | New attribute after `fit`, for every model: the expected number of samples in each state, from the last E-step. | none (new) |
| `covars_floor` | New `GaussianHMM` parameter. A positive number floors the covariances after every M-step that updates them: variances (`"spherical"`, `"diag"`) and eigenvalues (`"full"`, `"tied"`) below it are raised to it. It is independent of `min_covar`, which keeps its one effect, the term added to the covariance that starts the fit. | `covars_floor=None` (default): 0.3.3's fit |
| `kmeans_params` | New parameter of `GaussianHMM`, `GMMHMM` and `VariationalGaussianHMM`: a dict of keyword arguments for every scikit-learn `KMeans` of the start (for `GMMHMM`, the one over all samples and the one over each state's samples), such as `n_init`, `max_iter` or `tol`. `n_init` is 10 unless the dict gives it; `n_clusters` and `random_state` come from the model, and `fit` refuses either key with `ValueError`. The dict is passed on as given and is not modified. | `kmeans_params=None` (default) or `{}`: 0.3.3's start |
| `n_threads` | New parameter of every model: `fit` computes the forward and backward passes and the expected transition counts of the sequences of a block on that many threads, or on as many as the processors the process may use when Python reports fewer (`os.process_cpu_count()`, else the size of `os.sched_getaffinity(0)`, else `os.cpu_count()`; a limit on CPU time is not seen; on Python 3.13 and later, `-X cpu_count` and `PYTHON_CPU_COUNT` set the count `os.process_cpu_count()` reports, which can be above or below those processors), each sequence on one thread as it is with one; the statistics are added in `lengths` order. Above one thread a block holds at least as many sequences as the threads it uses. `n_threads` keeps the value given. Prediction uses one thread. | `n_threads=1` (default): no thread is started and no processor count is read; 2 and 4 give the fits of 1 in the check below |
| `filtered` | New keyword-only parameter of `predict_proba`, every model: with `filtered=True`, row `t` is the probability of each state given the samples of its sequence up to `t` (filtering), from the forward pass alone, where the default conditions on every sample of the sequence (smoothing). Row `t` equals the last row of `predict_proba(X[:t + 1])` up to rounding. With `lengths`, each sequence starts from its first sample. Under `"scaling"` a sequence that underflows falls back as in the underflow row. | `filtered=False` (default): 0.3.3's posteriors |

A model pickled by hmmlearn 0.3.3 loads with `covars_floor=None`,
`kmeans_params=None` and `n_threads=1`, and for a spherical model stores the
same variances as before.

## How equality is checked

`scripts/bit_equality.py` fits a fixed list of models with a reference and
with this package, each in its own environment, and compares the two sets of
results byte for byte. The check that blocks a change takes the previous
release of this package as its reference and allows only the exceptions
named against that release, E15 to E20 now. Beside it, until 1.0,
the same cases, but for those that name a release of this package (below),
are compared with hmmlearn 0.3.3, with the exceptions E1 to E14 below, as a
report that does not block.
`scripts/test_bit_equality.py` tests the comparison itself: it must fail on a
one-ulp change, a flipped state, a changed shape or a missing key, and each
exception below must excuse its own difference and nothing else.

* **Reference.** The release that `ref_tag` in `scripts/ci_bit_equality.sh`
  names, taken from this repository at the commit `ref_commit` names; for the
  report, hmmlearn 0.3.3 built from its upstream tag. Each is built with the
  same compiler and build settings as this package, so a difference comes
  from the change and not from the build.
* **Environments.** Each reference in its own environment, with the same
  Python, numpy, scipy, scikit-learn and threadpoolctl versions as this
  package's environment;
  `compare` refuses to compare otherwise. The floor cell of
  `scripts/ci_bit_equality.sh` sets numpy's `NPY_DISABLE_CPU_FEATURES` to turn
  its AVX-512 loops off, in each of its environments and in the report's, and
  stops if numpy still reports one on: with them, numpy before 2.0.2 leaves
  hmmlearn 0.3.3's `full` and `tied` log-densities to memory placement (the
  log-determinant above), and the two packages would not take the same loop.
* **One thread.** `dump` refuses to run unless `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` are `1`, and fits every case
  inside `threadpool_limits(limits=1)`. Where a start is seeded, hmmlearn
  0.3.3's k-means partial sums depend on the order threads finish, and this
  package's start is its one-thread start (the k-means row above), so the two
  are compared at one thread. The comparison leaves `n_threads` at 1; `dump
  --n-threads N` fits this package's models with `n_threads=N`, which run no
  more threads than the processors the process may use, a dump compared with
  the one-thread dump of the same environment, file by file.
* **Data.** Generated inside the script by `numpy.random.RandomState(10)`: a
  three-state Markov chain, two sequences of 300 and 200 samples, with Gaussian
  (three features and one), Gaussian mixture, categorical, multinomial and
  Poisson emissions. Two further Gaussian families carry a state that collapses
  onto repeated rows and a feature with no spread, so that a covariance floor
  binds. Three more copy the three-feature Gaussian, the Gaussian mixture and
  the Poisson families with one sample of the first sequence (row 50) set to
  1000, far from every state. A further family draws the three-state chain
  and the three-feature Gaussian, Gaussian mixture, categorical, multinomial
  and Poisson emissions with `RandomState(10)` on 220 sequences whose lengths
  run through 1, 2, 3, 5, 8, 13, 21, 34, 55 and 89, 22 times, 5082 samples in
  all. Two more families are drawn with `RandomState(10)`, each from its own
  generator: a left-to-right chain, which starts in the first state and from
  each state stays or moves to the next with probability 0.5 until the last,
  which it keeps (the matrices of hmmlearn's tutorial), with the
  three-feature Gaussian and the categorical emissions, on 10 sequences of 10
  samples; and a four-feature Gaussian of the three-state chain on 40
  sequences whose lengths run through 1, 2, 3, 5, 8, 13, 21, 34, 55 and 89,
  four times, 924 samples in all. The hash of every input is recorded and
  compared.
* **Fits.** All seven model classes, every covariance type, both
  implementations (`"log"`, `"scaling"`), a fixed start (`init_params=""`,
  parameters set from the generator's values moved by a fixed amount) and a
  seeded start (`random_state=0`), ten iterations. For `GaussianHMM` the
  `params` `"stmc"` (with and without `tol=-inf`), `"stm"`, `"st"` and `"stc"`.
  On the short sequences every class is fitted the same way, `GaussianHMM`
  with `"stmc"` and `tol=-inf` only. Further cases fit `GaussianHMM`,
  `GMMHMM`, `PoissonHMM`, `CategoricalHMM` and `MultinomialHMM` from the fixed
  start with priors of their documented shapes, valued as in hmmlearn's
  `test_fit_with_priors` (`10 * p + 2` for a Dirichlet prior on probabilities
  `p`, the generating means and covariances with weight 2, plus
  `n_features` for the `full` and `tied` covariances; for `GMMHMM` the
  same for the mixture weights, so that none can become negative, and
  `covars_prior=1.0` as in hmmlearn's `test_gmm_hmm`; 2 in each of the
  `n_components` entries of both `PoissonHMM` rate parameters, which 0.3.3
  reads along the features, as many as states in that data, to the same
  prior); fit `GaussianHMM` and `CategoricalHMM` on the left-to-right
  families from its own start and transition matrix, zeros included, with
  those priors, and from the fixed start with priors below one
  (for `GaussianHMM` `1 / n_components` on the start and transitions, for
  `CategoricalHMM` `1 / n_features` on the emissions only, the variational
  models' defaults), so that the update's clip at zero decides some entries;
  fit `GaussianHMM` from the tutorial's start and transition matrix with its
  `init_params="mc"`; fit `GaussianHMM` and `GMMHMM` `full`
  and `tied` on the four-feature family as on the short sequences; build
  the prior cases and the variational models with `set_params` after
  construction, `n_iter`, `tol` and `verbose` given to the constructor;
  build the eight four-feature `GaussianHMM` fits and one
  `VariationalGaussianHMM` and one `VariationalCategoricalHMM` model of the
  `set_params` cases again, with `n_iter=1` (and `tol=inf` where the case
  sets `tol`) given to the constructor and every keyword, `n_iter` and `tol`
  among them, to `set_params`; and fit `VariationalCategoricalHMM` without
  `"s"`, without `"t"` and without `"e"` in `params`, and
  `VariationalGaussianHMM` without `"s"` and without `"t"`, from the seeded
  start. hmmlearn's models of these cases are given, by assignment, the point
  estimates its `fit` does not set: before the fit a uniform `transmat_` where
  `"t"` is left out, of which 0.3.3's loop reads the row sums only, and after
  it each estimate whose letter is left out, the posterior over its total,
  each row over its own for the matrices, as its M-step computes them. Those
  estimates are compared with the script's transcription of 0.3.3's
  expression, not with code 0.3.3 ran; the posteriors, `monitor_.history` and
  the predictions are 0.3.3's own. This package's models are left as `fit`
  returns them. Last, `CategoricalHMM`, `MultinomialHMM` and `PoissonHMM` are
  fitted from the seeded start of their two-sequence cases, with both
  implementations, twice on one object, and once with two more samples
  (below), the `MultinomialHMM` then built with `n_trials=None` (the `refit`
  cases); and a `GMMHMM` with three mixture components, as many as states,
  is fitted on the four-feature family from the seeded start, with both
  implementations, as `full`, and as `tied` and then as `full` on one
  object (the `leftover` cases). Last come the cases of the branches 0.6.0
  added, which name that release: from the fixed start with the first
  state's start probability and every transition into it set to zero, each
  row then divided by its new sum, so that the state gets no posterior mass,
  `GaussianHMM` with `"stmc"` and with `"mc"`, `GMMHMM` with the default
  `params` and with `"c"`, and `PoissonHMM` with a `lambdas_prior` of 2 and
  a `lambdas_weight` of 0 in each entry; from the fixed start with the
  second mixture component of the first state weighted zero, `GMMHMM` with
  the default `weights_prior` (`spherical`, `diag`, `full`) and with
  `1 / n_mix` (every type); `PoissonHMM` from the fixed start with one
  `lambdas_prior` entry per state, twice the generating rates averaged over
  the features, and a `lambdas_weight` of 2; and `VariationalGaussianHMM`
  `spherical`, `diag` and `full` with `"stc"` from the seeded start. Each
  with both implementations. After them come two `CategoricalHMM` fits from
  the fixed start with the first state's start probability and every
  transition into it set to zero, as above, with the default `params` and
  both implementations: they reach no branch 0.6.0 added and name 0.6.0, the
  release E17 is named against.
* **Underflow cases.** 33 cases with `implementation="scaling"` in which the
  scaled forward pass underflows: each predicts on the first sequence alone,
  with `"log"` as well, or fits on both sequences. The models start from the
  fixed start on the far families (`GaussianHMM`, `GMMHMM`, `PoissonHMM`),
  from the fixed start with the first emission probability of every state
  set to 1e-320 (`CategoricalHMM`, `MultinomialHMM`), or from the seeded
  scaling fit on the clean family, refitted without initialization (the
  variational models; for `VariationalCategoricalHMM` the first posterior
  emission count of every state set to 1e-5, and no prediction case). In two
  `CategoricalHMM` cases that probability is zero: 0.3.3 raises
  `ValueError`, this package `NumericalError`, with the message that says the
  sequence has probability zero (E14).
* **Compared.** Every fitted attribute, `monitor_.history`, the score, `aic`
  and `bic` where the model has them, both decodes, `predict_proba`, a sample
  drawn with `random_state=1`, `covars_`, the parameters, and the exception
  type of a call that raises; for the fits made once with two more samples,
  then a sample drawn with `random_state=0` and last one drawn without
  `random_state`. The sufficient
  statistic of the last M-step is compared with `state_occupancy_`, and
  `stop_reason_` with the reason recomputed from `monitor_.history`, the
  number of iterations and the parameters `tol` and `n_iter`;
  `n_covars_regularized_` with the covariance matrices whose plain Cholesky
  factorization fails at the entry of each M-step, counted by the subclass
  below. Each fit
  is repeated with a subclass that records the statistics; the package
  computes that fit sequence by sequence and the first one by blocks of
  sequences, and every array of the two must be equal. In the comparison with
  hmmlearn 0.3.3, the models 0.3.3 pickled from its fits are loaded by this
  package and probed again; the check against the previous release loads no
  pickled model, as a model saved by one minor release is not promised to
  load in another (`RELEASING.md`). `normalize` and `fill_covars` are called
  on fixed arrays.
* **Exceptions.** A difference is accepted only if its exception is passed to
  `--allow` and it has exactly the shape the exception describes. Anything
  else is a difference. Each exception names the release it is a difference
  from, and `compare` refuses `--allow` with an exception named against a
  release other than the reference it is given. The exceptions E1 to E14
  below are differences from hmmlearn 0.3.3, and only the report passes them.
  The check against the previous release passes the exceptions named against
  that release (`allow` in `scripts/ci_bit_equality.sh`), E15 to E20 now,
  the six exceptions named against 0.6.0; the release step that
  moves the reference removes them (`RELEASING.md`).
* **Cases a reference leaves out.** A case may name the first release of this
  package that runs it: the first with the option the case uses or the branch
  it reaches or, for a case added to show a change named against a release,
  that release. A dump of hmmlearn, or of an older release of this package (a
  version of three numbers, as a build from its tag records it), leaves that
  case out and records it, whether or not it could fit it; a build between
  two releases runs every case. `compare` reports such a case once, apart
  from the differences, without comparing it. A case missing from one dump
  for any other reason makes the two dumps not comparable. The cases of the
  branches 0.6.0 added and the two `CategoricalHMM` cases added for E17 (the
  last under "Fits") name 0.6.0: the check against
  the previous release compares them, and the comparison with hmmlearn 0.3.3
  leaves them out. The check against the previous release refuses this package
  when it is a release older than a case's first release: its dump would leave
  that case out (`check-version` in `scripts/bit_equality.py`).

### Exceptions of the comparison with the previous release

| Id | Item | What is excused |
|---|---|---|
| E15 | E-step error named | the error of `fit` in a fit case, where 0.6.0 raised `ValueError` with numpy's message `array must not contain infs or NaNs` and this package raises `NumericalError` whose whole message is the one that names the parameter first not finite, the M-step that left it and the E-step that raised, its iterations consistent (the E-step follows that M-step, right after it unless every M-step since left a value not finite, and then the message names the parameter of the last M-step), followed by the sentence a model may add, the class excused only where E18 is allowed too, and counted under both; every array and every other error of the case is still compared. In the check, the four `GMMHMM` fits, `full` and `tied`, of the cases with a state that gets no posterior mass |
| E16 | `"scaling"` probability zero named | the error of `score`, `decode(algorithm="map")` and `predict_proba` of the `"zero"` prediction case and of `fit` of the `"zero"` fit case, where 0.6.0 raised `ValueError` "forward pass failed with underflow; a sequence has probability zero under the model (its log-probability is -inf)" and this package raises `NumericalError` whose whole message is the same with "(the first at index 0; its log-probability is -inf)" in place of the parenthesis, the class excused only where E18 is allowed too, and counted under both; every array and every other error of the two cases is still compared |
| E17 | State without expected counts keeps its rows | in a fit case with a state that gets no posterior mass, each row of `transmat_`, and of a `CategoricalHMM`'s `emissionprob_`, that is all zeros in 0.6.0 and in this package is, byte for byte, the row of the case's start or, in a fit that raised the same error in both, or errors that E15 or E18 excuses, NaN in every entry; and, where `transmat_` is so excused and this package's fit did not raise, the results of `score`, `decode` with either algorithm, `predict_proba`, `sample`, `aic` and `bic`, where 0.6.0 raised `ValueError` "transmat_ rows must sum to 1 (got row sums of [0. 1. 1.])" and this package returns values that are all finite, the decoded and sampled states among the model's; and, in a case where a row is so excused as NaN, an entry of any array that is NaN in both and differs from 0.6.0's only in the sign bit, as later iterations compute with the kept row where 0.6.0 computed with the row of zeros and a NaN they give can have the other sign (it does in the two `PoissonHMM` fits in the check's floor cell, numpy 1.26.0 and scipy 1.11.2); every other row, array and error of the case is still compared. In the check, of those cases, the eight `GaussianHMM` fits with `"stmc"`, the eight `GMMHMM` fits with the default `params` (four of them also under E15) and the two `PoissonHMM` fits among the cases of the branches 0.6.0 added, and the two `CategoricalHMM` fits added for E17 |
| E18 | Class of the numerical errors | the class of an error of any step, where 0.6.0 raised `ValueError` and this package raises `NumericalError` with the same message, the whole message one of three: "'covars' must be symmetric, positive-definite", of a covariance that cannot be factored (a covariance assigned and refused has another message, which names its component); `fit`'s message for a parameter that is not finite when its loop ends; and the `"scaling"` message that names a sequence of probability zero by its index; and, where E15 or E16 excuses a message, the class of that error; every array and every other error of the case is still compared. In the check, of the cases with a state that gets no posterior mass, the eight `GMMHMM` fits with the default `params` (four of them under E15 too) and the two `PoissonHMM` fits with a `lambdas_weight` of 0, and the two `"zero"` underflow cases (under E16 too) |
| E19 | `stop_reason_` | `stop_reason_`, which only this package records, in a fit case and in the fit of an underflow case: after a fit that returned, a string equal to the reason recomputed from this package's `monitor_.history`, number of iterations and parameters `tol` and `n_iter`: `"n_iter"` when no iteration ran; else, when the last change of the history is below `tol`, `"decrease"` if that change is a fall of more than the square root of float64's machine epsilon and `"tol"` if not; else `"n_iter"`, with as many iterations run as `n_iter`. `"monitor"` is refused, as no case assigns a monitor; after a fit that raised the attribute must be absent. Every other array and error of the case is still compared. In the check, every such fit that returns |
| E20 | `n_covars_regularized_` | `n_covars_regularized_`, which only this package records, in a fit case and in the fit of an underflow case of a `GaussianHMM` or `GMMHMM`: after a fit that returned, an integer that is not negative; 0 for a `spherical` or `diag` model (the `covariance_type` of the last fit); for `full` and `tied`, in a fit case, equal to the count that the subclass recording the statistics makes on both sides, over the fit, of the covariance matrices whose plain `scipy.linalg.cholesky` raises `LinAlgError` at the entry of each M-step (a matrix that is not finite is not counted), recorded as `m01_unfactored_covars` and compared as any other array; in the fit of an underflow case, which is not repeated with that subclass, at most one per covariance matrix and iteration. After a fit that raised, and on any other class, the attribute must be absent. Every other array and error of the case is still compared. In the check, every such fit that returns |

### Exceptions of the comparison with hmmlearn 0.3.3

| Id | Item | What is excused |
|---|---|---|
| E1 | spherical `covars_` | the shape of `_covars_` and `covars_` of a spherical `GaussianHMM`; every value equal to 0.3.3's |
| E2 | spherical `sample()` | rows drawn in a state other than the first, when there is more than one feature; the states and the first state's rows equal |
| E3 | MAP decode | the log-probability, equal to the log of the posteriors 0.3.3 summed, recomputed from `predict_proba` |
| E4 | covariances without means | `params` with `"c"` and not `"m"`: not compared, the fit must not raise and every array must be finite; the parameters this package adds (E6) and the state of numpy's global generator after the fit are still compared |
| E5 | `normalize` axis 0 | zero-sum slices: NaN before, 0 now |
| E6 | additions | `state_occupancy_`, `stop_reason_` (its value recomputed as E19 does), `n_covars_regularized_` (checked as E20 does; where E4 applies, against this package's recount only), the parameter `covars_floor` with value `None`, the parameter `kmeans_params` with value `None` and the parameter `n_threads` with value 1 |
| E7 | scaling underflow | the underflow cases: 0.3.3 raises the underflow error and this package returns; a prediction on one sequence is finite and equal byte for byte to 0.3.3's result with `implementation="log"` (the MAP log-probability as E3 recomputes it); a fit must not raise and every array must be finite; the state of numpy's global generator after the fit is still compared |
| E8 | `PoissonHMM` priors | the fits of a `PoissonHMM` with a non-zero `lambdas_prior` or `lambdas_weight`: the fitted arrays, the scores, the decodes, the posteriors, the sample and the recorded statistics are not compared; neither package may raise, every array of this package must be finite, and the first value of `monitor_.history` (computed before any M-step), the number of iterations, the parameters, the generator state where both models hold one and each array's shape and type must be equal. The models 0.3.3 pickled from those fits are loaded and probed like every other |
| E9 | `GMMHMM` start from a small cluster | the state of numpy's global generator after a fit of a `GMMHMM` given a `random_state`, where this package left it as the check seeded it before the model; nothing else. In the check only the four `GMMHMM` underflow fits reach a cluster smaller than `n_mix`; their start is fixed, so no fitted array moves, and the check sees the change only through that state |
| E10 | `GMMHMM` free weights | `aic` and `bic` of a `GMMHMM` fit, and of the model 0.3.3 pickled from it, where 0.3.3's value is, to the bit, `-2 * score + 2 * n` (`aic`) or `-2 * score + n * log(n_samples)` (`bic`), with its score and the whole number `n` its `aic` gives, and this package's value is, to the bit, the same expression with `n + (n_components - 1) * (n_mix - 1)`; the score and everything else are still compared |
| E11 | `set_params` and the monitor | the ten fits built with `n_iter=1`, and `tol=inf` where the case sets `tol`, given to the constructor and every keyword of the case, `n_iter` and `tol` among them, given to `set_params`: the eight four-feature `GaussianHMM` fits, and one `VariationalGaussianHMM` and one `VariationalCategoricalHMM` fit of the `set_params` cases. Each is compared, byte for byte, with 0.3.3's result for its twin, the same model given `n_iter` and `tol` to its constructor (the four-feature fit, or the `set_params` case), not with 0.3.3's result for the same calls: every fitted array, `monitor_.history`, the probes, the parameters and the errors, every other exception applying as for any case. A case whose 0.3.3 result equals its twin's is a difference. The models 0.3.3 pickled from these fits are loaded, probed and compared with 0.3.3's own results for them, without the exception |
| E12 | `random_state` and `n_trials` after `fit` | for `CategoricalHMM`, `MultinomialHMM` and `PoissonHMM`: the parameter `random_state`, a generator in 0.3.3 and the seed here, and the generator state 0.3.3's model holds after `fit`, which this package's model does not hold; the parameter `n_trials` of the fits built with `n_trials=None`, the row totals in 0.3.3, all 5, and `None` here; in the fits made once with two more samples, the sample drawn without `random_state`, where this package's equals, byte for byte, the sample 0.3.3 draws with `random_state=0` and 0.3.3's own two samples differ. The six fits that call `fit` twice on one object are compared, byte for byte, with 0.3.3's result for their twin, the same model fitted once (the two-sequence case), not with 0.3.3's result for the same calls: every fitted array, `monitor_.history`, the probes, the parameters and the errors, every other exception applying as for any case. A case whose 0.3.3 result equals its twin's is a difference. In the fits made once with two more samples, the sample without `random_state` must be the one described, `n_trials` built as `None` must stay `None`, and 0.3.3's two samples must differ, or the case is a difference, even where the two packages agree. The models 0.3.3 pickled from these fits are loaded, probed and compared with 0.3.3's own results for them, without the exception |
| E13 | `GMMHMM` priors after `fit` | the five prior parameters of a `GMMHMM` fit: 0.3.3's value is an array of the shape its `fit` stores, for the model's covariance type, `n_components` and `n_mix` and the width of `X`, and equals, entry for entry and of the same type, this package's value broadcast to that shape, a `None` covariance prior standing for the number 0.3.3 fills it with. The two `leftover` fits made as `tied` and then as `full` on one object are compared, byte for byte, with 0.3.3's result for their twin, a new `full` model fitted once, not with 0.3.3's result for the same calls: every fitted array, `monitor_.history`, the probes, the parameters and the errors, every other exception applying as for any case. A case whose 0.3.3 result equals its twin's is a difference. The models 0.3.3 pickled from these fits are loaded, probed and compared with 0.3.3's own results for them, without the exception |
| E14 | `"scaling"` probability zero | the two `"zero"` underflow cases: 0.3.3 raises the underflow error, this package the `NumericalError` whose message says a sequence has probability zero, in `score`, `decode(algorithm="map")` and `predict_proba` of the prediction case and in `fit` of the fit case; every other result and error of the two cases, the `implementation="log"` predictions and Viterbi included, is still compared |

### Running it

`scripts/ci_bit_equality.sh` builds the previous release from its commit and
this package in two environments with the same versions, runs the suite and
compares the two; `scripts/ci_hmmlearn_report.sh` then builds hmmlearn 0.3.3
from its tag in a third environment and compares it with this package
(`RELEASING.md` gives both commands). By hand, in two environments with the
same versions, one with the reference installed and one with this package,
the first `dump` in the reference's environment, `--allow` given the
exceptions `allow` lists in `scripts/ci_bit_equality.sh`:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -I scripts/bit_equality.py dump --package hmmcraft --out REF
    python -I scripts/bit_equality.py dump --package hmmcraft --out FORK
    python -I scripts/bit_equality.py compare REF FORK --allow E15,E16,E17,E18,E19,E20

and against hmmlearn 0.3.3:

    python -I scripts/bit_equality.py dump --package hmmlearn --out REF
    python -I scripts/bit_equality.py dump --package hmmcraft --out FORK \
        --load-pickles REF
    python -I scripts/bit_equality.py compare REF FORK \
        --allow E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14

The exit status is 0 for equal, 1 for a difference (each one is printed) and 2
when the dumps cannot be compared. The tests of the check run with
`python -m pytest scripts/test_bit_equality.py`, with this package installed;
without it the tests that fit are skipped.

### Results of the comparison with hmmlearn 0.3.3, up to 0.6.0

These are the results recorded while hmmlearn 0.3.3 was the check's
reference, up to 0.6.0, each on the data, versions and thread count it
names. The report that compares with it now gives its verdict in the summary
of each CI run.

Synthetic data as above (`RandomState(10)`, model seed 0, sample seed 1),
Python 3.12.3, Linux x86_64, one thread, 374 fits and the utility arrays, the
tree at version `0.3.3.post47+g489eb03db` (the last commit that changes the
package or the check; later commits change documentation only), E1 to E6
allowed:

| Environment | numpy | scipy | scikit-learn | Result |
|---|---|---|---|---|
| minimum versions | 1.26.0 | 1.11.2 | 1.3.1 | equal apart from E1 to E6 |
| newest versions | 2.5.4 | 1.18.1 | 1.9.1 | equal apart from E1 to E6 |

With the log-determinant row above (the log in place on a contiguous copy)
added to that tree's package, the check gives the same result in both
environments, on the same data, versions and thread count, on a Linux x86_64
CPU without AVX-512.

The package with that change, run by `scripts/ci_bit_equality.sh` as it was
then (the comparison with hmmlearn 0.3.3 is now
`scripts/ci_hmmlearn_report.sh`) on GitHub-hosted Linux x86_64 runners whose
CPU reports AVX-512 (`avx512f`), AMD and Intel, gives the same result on the
same data and thread count, with Python 3.12.16, threadpoolctl 3.8.0 and the
versions in the table: in the minimum-versions cell with numpy's AVX-512
targets turned off, as the script does, and in the newest-versions cell with
them on.

At the tree that adds the underflow cases and E7, which includes every change
to the package since the tree above, the check gives equal apart from E1 to E7
on the same data, with Python 3.12.3, one thread, 374 fits, the 33 underflow
cases and the utility arrays, in both environments: numpy 1.26.0, scipy
1.11.2, scikit-learn 1.3.1, and numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1.

At the tree that computes the `diag` and `spherical` log-density and the
`full` and `tied` statistic in C++ and makes `GMMHMM` compute its mixture
densities once per E-step, which includes every change to the package since
the tree of the underflow cases, the check gives equal apart from E1 to E7 on
the same data, cases and versions as that tree, with Python 3.12.3, Linux
x86_64 and one thread.

At the tree that runs the k-means start on one thread (the k-means row above),
which includes every change to the package since the tree of the mixture
densities, the check gives equal apart from E1 to E7 on the same data and
cases, with Python 3.12.3, Linux x86_64, one thread and threadpoolctl 3.8.0,
in both environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, and
numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1. With threadpoolctl 3.5.0 on
both sides in the first environment, the result is the same, and every array
of the package's dump is byte for byte the one with 3.8.0.

At the tree that adds the family of many short sequences, which changes the
check and its tests only, the check gives equal apart from E1 to E7 on the data
above, with Python 3.12.3, Linux x86_64, one thread, 428 fits (54 on the short
sequences), the 33 underflow cases and the utility arrays, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0.
In each environment, the package's results for the cases of the tree before
are byte for byte that tree's.

At the tree that computes the E-step by blocks of sequences, which includes
every change to the package since the tree of the short sequences, the check
gives equal apart from E1 to E7 on the same data and cases, with Python
3.12.3, Linux x86_64 and one thread, in both environments: numpy 1.26.0,
scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4,
scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each environment,
the package's results are byte for byte those of the tree before.

At the tree that factors each `full` and `tied` covariance of a `GaussianHMM`
once per E-step, which includes every change to the package since the tree
of the blocks, the check gives equal apart from E1 to E7 on the same data and
cases, with Python 3.12.3, Linux x86_64 and one thread, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl
3.8.0. In each environment, the package's results are byte for byte those of
the tree before.

At the tree that adds `n_threads`, which includes every change to the package
since the tree of the factored covariances, the check gives equal apart from
E1 to E7 on the same data and cases, with Python 3.12.3, Linux x86_64 and one
thread, in both environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1,
threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1,
threadpoolctl 3.8.0. In each environment, the package's results are byte for
byte those of the tree before, and its dumps with `--n-threads 2` and
`--n-threads 4` (the thread variables still at 1) hold the bytes of its
one-thread dump. In the same environments,
`src/hmmcraft/tests/test_kernel_threads.py` compares, as bytes, the fits of
every model class on 2 and 4 threads and on more threads than sequences with
the fit on one thread, on its seeded data (`RandomState(10)`, the sequence
lengths of `src/hmmcraft/tests/test_estep_blocks.py`), and the block
functions' results on several threads with those of the per-sequence
functions (`RandomState(0)`).

At the tree that adds the prior, left-to-right, four-feature and `set_params`
cases and the `aic` and `bic` probes, which changes the check and its tests
only, the check gives equal apart from E1 to E7 on the data above, with Python
3.12.3, Linux x86_64, one thread, 526 fits (98 in the added families), the 33
underflow cases and the utility arrays, in both environments: numpy 1.26.0,
scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy
1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each environment, the
package's results for the cases of the tree before are byte for byte that
tree's, and its dumps with `--n-threads 2` and `--n-threads 4` hold the bytes
of its one-thread dump.

At the tree that updates the `PoissonHMM` rates per state under a prior and
adds E8, which includes every change to the package since the tree of the
added families, the check gives equal apart from E1 to E8 on the same data
and cases, with Python 3.12.3, Linux x86_64 and one thread, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl
3.8.0. Without E8 it differs in the four `PoissonHMM` fits with priors and
nowhere else. In each environment, the package's results for every other
case are byte for byte those of the tree before.

At the tree that keeps the mean and covariance of a `GaussianHMM` state
without posterior mass, the check gives equal apart from E1 to E8 on the same
data and cases, with Python 3.12.3, Linux x86_64 and one thread, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl
3.8.0. In each environment, the package's results for every case are byte for
byte those of the tree before.

At the tree that keeps a `GMMHMM` covariance whose update is 0 / 0, the check
gives equal apart from E1 to E8 on the same data and cases, with Python
3.12.3, Linux x86_64 and one thread, in both environments: numpy 1.26.0,
scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy
1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each environment, the
package's results for every case are byte for byte those of the tree before.

At the tree that clips a negative `GMMHMM` mixture weight, the check gives
equal apart from E1 to E8 on the same data and cases, with Python 3.12.3,
Linux x86_64 and one thread, in both environments: numpy 1.26.0, scipy
1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy
1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each environment, the
package's results for every case are byte for byte those of the tree before.

At the tree that reads a one-dimensional `PoissonHMM` prior per state, the
check gives equal apart from E1 to E8 on the same data and cases, with Python
3.12.3, Linux x86_64 and one thread, in both environments: numpy 1.26.0,
scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy
1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each environment, the
package's results for every case are byte for byte those of the tree before.

At the tree that raises when `fit` ends with a parameter that is not finite,
the check gives equal apart from E1 to E8 on the same data and cases, with
Python 3.12.3, Linux x86_64 and one thread, in both environments: numpy
1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy
2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each
environment, the package's results for every case are byte for byte those of
the tree before.

At the tree that draws the means of a `GMMHMM` start from a small cluster
from `random_state` and adds E9, the check gives equal apart from E1 to E9 on
the same data and cases, with Python 3.12.3, Linux x86_64 and one thread, in
both environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1,
threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1,
threadpoolctl 3.8.0. Without E9 it reports the state of numpy's global
generator after the four `GMMHMM` underflow fits and nothing else. In each
environment, the package's results for every other case are byte for byte
those of the tree before, and the four cases differ from it only in that
state.

At the tree that adds `kmeans_params`, the check gives equal apart from E1 to
E9 on the same data and cases, with Python 3.12.3, Linux x86_64 and one
thread, in both environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1,
threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1,
threadpoolctl 3.8.0. In each environment, the package's results for every case
are byte for byte those of the tree before.

At the tree that converts float16 and long double arrays before `scipy.linalg`,
the check gives equal apart from E1 to E9 on the same data and cases, with
Python 3.12.3, Linux x86_64 and one thread, in both environments: numpy
1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy
2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each
environment, the package's results for every case are byte for byte those of
the tree before. The check fits float64 data, which the conversion leaves
alone. A long double array holding a NaN, an infinity or a value beyond
float64's range reaches scipy unconverted, and scipy warns or raises as
before. A finite long double array holding a value below float64's normal
range is converted by this package: under `np.errstate(under="raise")` the
`FloatingPointError` carries numpy's message, "underflow encountered in cast".
With scipy 1.11.2's CPython 3.11 wheel, 0.3.3 raises it at the same point with
the message of scipy's LAPACK wrapper, numpy's error being its cause; with
scipy 1.11.2 on CPython 3.12 and with scipy 1.18.1, both give numpy's message.
`src/hmmcraft/tests/test_deprecated_numpy_use.py` fits, scores and
decodes `full` and `tied` `GaussianHMM` and `GMMHMM` with float16 and long
double `X` and `covars_`, and computes `get_stationary_distribution` of a
float16 and a long double `transmat_`, on its seeded data (start values drawn
as in `src/hmmcraft/tests/test_gaussian_hmm.py` from `RandomState(10)`, and
100 samples drawn from the model with `random_state=0`, plus one third
computed in long double). In both environments, these results are byte for
byte those of the tree before, with the same dtypes and warnings, but for the
`DeprecationWarning`s scipy 1.18.1 gave there, and the test compares them with
the results given when scipy is given these arrays converted by hand as scipy
converts them.

At the tree that gives scipy a float64 `MultinomialHMM` row off 1 with its
last entry set, the check gives equal apart from E1 to E9 on the same data
and cases, with Python 3.12.3, Linux x86_64 and one thread, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl
3.8.0. In each environment, the package's results for every case are byte
for byte those of the tree before. No row that the check's `MultinomialHMM`
cases give scipy sums further from 1 than scipy 1.18.1 allows, in either
environment, so the check does not reach the change.
`src/hmmcraft/tests/test_multinomial_hmm.py` scores, decodes, samples and
fits a model with the row `[1/3 + 1e-9, 1/3, 1/3]` and compares it with the
model whose row ends in 1 minus its other entries, set by hand;
`src/hmmcraft/tests/test_emissions.py` compares what scipy is given, and the
results, with rows so set by hand. Both pass in both environments.

At the tree that counts the free mixture weights of every `GMMHMM` state and
adds E10, the check gives equal apart from E1 to E10 on the same data and
cases, with Python 3.12.3, Linux x86_64 and one thread, in both environments:
numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy
2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. Without E10 it
reports `aic` and `bic` of the 72 `GMMHMM` fits, all with three states and two
components, and of the 72 models 0.3.3 pickled from them, and nothing else. In
each environment, the package's results for every case are byte for byte those
of the tree before, but `aic` and `bic` of those 144 cases and of the four
`GMMHMM` underflow fits, which E7 excuses.

At the tree that factors each `full` and `tied` covariance of a `GMMHMM` once
per E-step, the check gives equal apart from E1 to E10 on the same data and
cases, with Python 3.12.3, Linux x86_64 and one thread, in both environments:
numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy
2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each
environment, the package's results for every case are byte for byte those of
the tree before. Every E-step of the check's 40 `GMMHMM` `full` and `tied`
fits, the eight on the four-feature family with its one-sample sequences among
them, and of its two `GMMHMM` underflow fits uses the factors computed once
for it; the check computes each fit sequence by sequence too, factoring at
every call, and every array of the two is equal.
`src/hmmcraft/tests/test_emissions.py` compares a state's weighted densities
with and without the factors, and `src/hmmcraft/tests/test_estep_blocks.py`
an E-step with them against one computed sequence by sequence, as bytes, with
their warnings and errors, in five numpy error states.

At the tree that gives the monitor the constructor built the `n_iter`, `tol`
and `verbose` set after construction and adds E11, the check gives equal
apart from E1 to E11 on the data above, with Python 3.12.3, Linux x86_64, one
thread, 536 fits (108 in the added families, 42 of them `set_params` cases),
the 33 underflow cases and the utility arrays, in both environments: numpy
1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy
2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. E11 applies to
the ten fits it names. Without E11 the check reports those ten fits, their
fitted arrays, `monitor_.history` and probes, and nothing else; the ten
models 0.3.3 pickled from them are equal. The tree before, run with the same
check, gives equal apart from E1 to E10 and reports the ten fits with E11. In
each environment, the package's results for every other case are byte for
byte those of the tree before.

At the tree that sets the variational point estimates no M-step sets and adds
the `letters` cases, the check gives equal apart from E1 to E11 on the data
above, with Python 3.12.3, Linux x86_64, one thread, 558 fits (130 in the
added families, 22 of them `letters` cases), the 33 underflow cases and the
utility arrays, in both environments: numpy 1.26.0, scipy 1.11.2,
scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1,
scikit-learn 1.9.1, threadpoolctl 3.8.0. The 22 `letters` fits and the 22
models 0.3.3 pickled from them are equal, E3 and E6 applying to them as to the
other fits. The tree before, run with the same check, reports differences in
those 22 fits and nowhere else: 10 raise `AttributeError` in `fit`, the
others lack the estimates and the predictions that read them. In each
environment, the package's results for every other case are byte for byte
those of the tree before.

At the tree that leaves `random_state` and `n_trials` as passed and adds E12
and the `refit` cases, the check gives equal apart from E1 to E12 on the data
above, with Python 3.12.3, Linux x86_64, one thread, 570 fits (142 in the
added families, 12 of them `refit` cases), the 33 underflow cases and the
utility arrays, in both environments: numpy 1.26.0, scipy 1.11.2,
scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1,
scikit-learn 1.9.1, threadpoolctl 3.8.0. Without E12 it reports, in the cases
of the tree before, `random_state` of the 40 `CategoricalHMM`,
`MultinomialHMM` and `PoissonHMM` fits and the generator state 0.3.3 holds
after them and after the `CategoricalHMM` underflow fit that raises in both,
and the 12 `refit` cases, and nothing else; the six fits made once with two
more samples differ only in `random_state`, that generator state, `n_trials`
and the sample drawn without `random_state`. The tree before, run with the
same check and E1 to E12, reports the 12 `refit` cases and nothing else. In
each environment, the package's results for the cases of the tree before are
byte for byte those of the tree before but for `random_state` and the
generator state, and 0.3.3's results for them are byte for byte those of the
run before.

At the tree that leaves the `GMMHMM` priors as passed and adds E13 and the
`leftover` cases, the check gives equal apart from E1 to E13 on the data
above, with Python 3.12.3, Linux x86_64, one thread, 574 fits (146 in the
added families, 4 of them `leftover` cases), the 33 underflow cases and the
utility arrays, in both environments: numpy 1.26.0, scipy 1.11.2,
scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1,
scikit-learn 1.9.1, threadpoolctl 3.8.0. Without E13 it reports, in the cases
of the tree before, 328 prior parameters of the 72 `GMMHMM` fits (each prior
not given at the shape 0.3.3 stores), and the 4 `leftover` cases, and nothing
else; the two `full` fits of that family differ only in their priors. The
tree before, run with the same check and E1 to E13, reports the two `tied`
then `full` cases and nothing else: `covars_weight` -8, the `tied` default,
where 0.3.3's new `full` model takes -6, and the fit that follows from it. In
each environment, the package's results for the cases of the tree before are
byte for byte those of the tree before but for the five priors (of those 72
fits and of the four `GMMHMM` underflow fits, where 0.3.3's fit raises and E7
compares no parameter), and 0.3.3's results for them are byte for byte those
of the run before.

At the tree that reports a sequence of probability zero and adds E14, the
check gives equal apart from E1 to E14 on the data above, with Python 3.12.3,
Linux x86_64, one thread, 574 fits, the 33 underflow cases and the utility
arrays, in both environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1,
threadpoolctl 3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1,
threadpoolctl 3.8.0. Without E14 it reports four differences, the errors of
the two `"zero"` `CategoricalHMM` cases (`score`, `decode(algorithm="map")`
and `predict_proba` with `implementation="scaling"` in the prediction case,
`fit` in the fit case), and nothing else.

At the tree that adds `filtered` to `predict_proba`, the check gives equal
apart from E1 to E14 on the data above, with Python 3.12.3, Linux x86_64, one
thread, 574 fits, the 33 underflow cases and the utility arrays, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0.
In each environment, the package's results for every case are byte for byte
those of the tree before.

At the tree that replaces the unusable `full` scale matrices of a
`VariationalGaussianHMM` that keeps its means, the check gives equal apart
from E1 to E14 on the data above, with Python 3.12.3, Linux x86_64, one
thread, 574 fits, the 33 underflow cases and the utility arrays, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0.
In each environment, the package's results for every case are byte for byte
those of the tree before.

At the tree that bounds the threads of `fit` by the processors the process may
use, which includes every change to the package since the tree of the full
scale matrices (the copies taken during `fit` among them), the check gives
equal apart from E1 to E14 on the data above, with Python 3.12.3, Linux x86_64,
one thread, 574 fits, the 33 underflow cases and the utility arrays, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0.
In each environment, the package's results for every case are byte for byte
those of the tree before; its dumps with `--n-threads 2` and `--n-threads 4`,
in a process that may use at least four processors, and with `--n-threads 4` in
a process limited to two (`taskset`), hold the bytes of its one-thread dump.
`src/hmmcraft/tests/test_kernel_threads.py` gives `fit` one, two, three and
eight usable processors, and none reported, and compares the fits on three
threads with the fit on one, as bytes.

At the tree that takes the sign of a `full` scale matrix's determinant from
the matrix itself, the check gives equal apart from E1 to E14 on the data
above, with Python 3.12.3, Linux x86_64, one thread, 574 fits, the 33
underflow cases and the utility arrays, in both environments: numpy 1.26.0,
scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl 3.5.0, and numpy 2.5.4, scipy
1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0. In each environment, the
package's results for every case are byte for byte those of the tree before.

At the tree that tests the `diag` and `spherical` scales of a
`VariationalGaussianHMM` that keeps its means, the check gives equal apart
from E1 to E14 on the data above, with Python 3.12.3, Linux x86_64, one
thread, 574 fits, the 33 underflow cases and the utility arrays, in both
environments: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1, threadpoolctl
3.5.0, and numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0.
In each environment, the package's results for every case are byte for byte
those of the tree before.

At the tree that supports Python 3.11, the check gives equal apart from E1 to
E14 on the data above, with Python 3.11.18, Linux x86_64, one thread, 574
fits, the 33 underflow cases and the utility arrays, in the minimum-versions
environment only: numpy 1.26.0, scipy 1.11.2, scikit-learn 1.3.1,
threadpoolctl 3.5.0. It ran with `scripts/ci_bit_equality.sh` as it was then,
on a GitHub-hosted runner whose CPU reports AVX-512 (`avx512f`), AMD, with
numpy's AVX-512 targets turned off, as the script does. Its dumps with
`--n-threads 2` and `--n-threads 4` hold the bytes of its one-thread dump.

This is the whole claim of the comparison with hmmlearn 0.3.3: no result is
stated for other data, other versions, other thread counts than those named
above, or another platform. The k-means row above states what its own test
compares.

With `covars_floor` left at `None`, the fits where a floor would bind
(`collapse` and `flat` families) are equal to 0.3.3's. With hmmlearn pull
request 588 applied alone, without the option, the check fails on exactly
those fits.

## A correction

The message of the merge `2ee7c48` says the side branch keeps the one commit
that changes fits off the first-parent history, "where every commit is
bit-equal to hmmlearn 0.3.3 apart from the named exceptions". That was wrong
for `e3e09b2`, which is on the first-parent history: two spherical
`fill_covars` cases differed from 0.3.3 by one ulp until `5754321` restored the
exact values. The check at the tree above, which includes `5754321`, shows no
such difference.
