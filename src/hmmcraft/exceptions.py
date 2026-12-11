"""Exception classes of the package."""

__all__ = ["NumericalError"]


class NumericalError(ValueError):
    """
    A computation failed on values that passed the model's checks.

    Raised when:

    * a ``full`` or ``tied`` covariance cannot be factored (Cholesky), even
      after ``1e-7`` is added to its diagonal: in ``fit``, in the
      predictions, and in ``stats.log_multivariate_normal_density``;
    * ``fit`` ends with a parameter its last M-step updated that holds NaN
      or an infinity, or an E-step raises ``ValueError`` after the M-step
      before it left such a value;
    * with ``implementation="scaling"``, a sequence has probability zero
      under the model.

    It is a ``ValueError``: ``except ValueError`` still catches it. An
    argument or a model refused before computing raises ``ValueError``
    itself; errors of numpy, SciPy and the compiled kernel keep their class.
    """
