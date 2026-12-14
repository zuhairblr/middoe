"""
Stopping rule of the design optimisers (pymoo pattern search and differential evolution).

A search stops at the first of:

* ``n_max_gen`` iterations (generations for DE; for pattern search one iteration is an exploration
  of every design variable in both directions, up to ``2 n`` evaluations);
* a stall: over the last ``window`` iterations the best value improved by less than ``ftol``
  relative to its size (``ftol <= 0`` turns this off: the search runs all its iterations);
* pattern search only: its step has shrunk below ``xtol`` (relative to each variable's range,
  default 1e-3; ``xtol <= 0`` turns this off). Pattern search often pauses for a few iterations and then improves again at a
  smaller step, so for it the step, not a pause, is the sign of convergence; its stall window is
  12 iterations (the step has then shrunk 4096-fold).

``reason`` tells which one ended the search.
"""
import math

import numpy as np
from pymoo.core.termination import Termination

DEFAULT_FTOL = 1e-6
DEFAULT_XTOL = 1e-3


def stall_window(method, n_max_gen):
    """Iterations over which a stall is judged: pattern search halves its step at each failed
    exploration, so a few iterations suffice; a population method needs longer."""
    if method == 'PS':
        return 12
    return int(min(max(10, n_max_gen // 10), 50))


def get_ftol(itr):
    """The stall tolerance of an ``itr`` dict (``'ftol'``, default 1e-6); ``'tolpp'``/``'tolmd'``
    keep their old meaning (none) so existing scripts are unchanged."""
    v = (itr or {}).get('ftol', DEFAULT_FTOL)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return DEFAULT_FTOL
    return v if math.isfinite(v) else DEFAULT_FTOL


class StallTermination(Termination):
    def __init__(self, n_max_gen, ftol=DEFAULT_FTOL, window=5, xtol=1e-6):
        super().__init__()
        self.n_max_gen = max(1, int(n_max_gen))
        self.ftol = float(ftol)
        self.window = max(1, int(window))
        self.xtol = xtol
        self.best = []
        self.reason = None

    def __deepcopy__(self, memo):
        # pymoo's minimize() copies the termination; keep this one, so .reason can be read after
        return self

    def _update(self, algorithm):
        try:
            f = float(np.min(algorithm.opt.get('F')))
        except Exception:  # noqa: BLE001
            f = math.inf
        self.best.append(f)
        n = len(self.best)
        if n >= self.n_max_gen:
            self.reason = f'reached {self.n_max_gen} iterations'
            return 1.0
        if self.ftol > 0 and n > self.window:
            old = self.best[-1 - self.window]
            if math.isfinite(old) and math.isfinite(f):
                scale = max(abs(old), abs(f), 1e-300)
                if old - f <= self.ftol * scale:
                    self.reason = (f'converged: improved by less than {self.ftol:g} (relative) '
                                   f'over the last {self.window} iterations')
                    return 1.0
        if self.xtol is not None and self.xtol > 0 and getattr(algorithm, '_delta', None) is not None:
            try:
                step = float(getattr(algorithm, '_rho', 1.0)) * float(np.max(algorithm._delta))
            except Exception:  # noqa: BLE001
                step = math.inf
            if step < self.xtol:
                self.reason = f'converged: pattern-search step below {self.xtol:g}'
                return 1.0
        return n / self.n_max_gen


def get_xtol(itr):
    """Pattern search: the step (relative to each variable's range) below which it has converged
    (``'xtol'``, default 1e-3: a tenth of a percent of each input's range; 0 turns the check off)."""
    try:
        v = float((itr or {}).get('xtol', DEFAULT_XTOL))
    except (TypeError, ValueError):
        return DEFAULT_XTOL
    return v if math.isfinite(v) else DEFAULT_XTOL


def termination(method, n_max_gen, ftol, xtol=DEFAULT_XTOL):
    """The stopping rule for ``method`` ('PS' or 'DE')."""
    return StallTermination(n_max_gen, ftol, stall_window(method, n_max_gen),
                            xtol=xtol if method == 'PS' else None)
