"""Small compatibility shims for older and newer NumPy.

``trapezoid`` is ``numpy.trapezoid`` (NumPy >= 2.0), else ``numpy.trapz``
(older NumPy; ``trapz`` was renamed in 2.0 and later removed).  Both compute
the same composite trapezoidal rule, so results do not depend on the version.
"""
import numpy as np

trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
if trapezoid is None:  # pragma: no cover - neither name present
    def trapezoid(y, x=None, dx=1.0, axis=-1):
        y = np.asanyarray(y)
        d = dx if x is None else np.diff(np.asanyarray(x), axis=axis if np.ndim(x) > 1 else 0)
        sl = [slice(None)] * y.ndim
        a, b = list(sl), list(sl)
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        return (d * (y[tuple(a)] + y[tuple(b)]) / 2.0).sum(axis)
