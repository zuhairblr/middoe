"""
Model of case study 1 in Tabrizi Z., Leal da Silva W.R., Bezzo F. (2026). *Two novel criteria for
model-based design of experiments in ill-conditioned systems.* Computers & Chemical Engineering 214,
109806. https://doi.org/10.1016/j.compchemeng.2026.109806 (eqs. 19.1-19.3).

A synthetic nonlinear benchmark built to be moderately ill-conditioned: three coupled states with
cross-couplings, trigonometric terms and several time scales, so that some parameter combinations
are excited much less than others.

States                     initial value     returned as ('tvo')
    x1(t)                  0.5               (not returned)
    y(t)                   1.0               y2   (the only measured response)
    x2(t)                  0.3               (not returned)

Controls
    u1 : u(t), time-variant control, piecewise constant ('tvi')     [-]
    w1 : w,    time-invariant control ('tii')                       [-]

Parameters theta = [theta1, theta2, theta3, theta4, theta5], true values [2.5, 1.5, 1.2, 0.5, 0.3].

    dx1/dt = theta1 (u - x1) + 0.5 sin(theta2 y) - 0.2 x1 x2
    dy/dt  = theta2 (w1 x1 - y) + theta1 cos(x2) - 0.3 y^2 / (1 + y^2) + 0.1 theta4 sin(t)
    dx2/dt = theta3 (w1 u - x2) + 0.4 sin(theta1 t) - 0.15 x1 y + 0.05 theta5 (x1 + y) - 0.08 theta4 x2

The initial states are part of the case study and fixed here (the y0 argument is not used). The
solver tolerances are the ones of the runs behind the paper.
"""
import numpy as np
from scipy.integrate import solve_ivp


def solve_model(t, y0, tii, tvi, theta):
    """MIDDoE 'pys' model entry point: returns {'tvo': {'y2': [...]}, 'tio': {}}."""
    t = np.asarray(t, dtype=float)                    # time grid [h]
    u1 = np.asarray(tvi['u1'], dtype=float)           # u(t) sampled on t
    w1 = float(tii['w1'])                             # time-invariant control
    th1, th2, th3, th4, th5 = np.asarray(theta, dtype=float)

    def rhs(tl, s):
        x1, y, x2 = s
        u = np.interp(tl, t, u1)
        dx1 = th1 * (u - x1) + 0.5 * np.sin(th2 * y) - 0.2 * x1 * x2                     # eq. 19.1
        dy = (th2 * (w1 * x1 - y) + th1 * np.cos(x2) - 0.3 * y ** 2 / (1 + y ** 2)
              + 0.1 * th4 * np.sin(tl))                                                  # eq. 19.2
        dx2 = (th3 * (w1 * u - x2) + 0.4 * np.sin(th1 * tl) - 0.15 * x1 * y
               + 0.05 * th5 * (x1 + y) - 0.08 * th4 * x2)                                # eq. 19.3
        return [dx1, dy, dx2]

    def jac(tl, s):                                   # analytical Jacobian of rhs
        x1, y, x2 = s
        return [[-th1 - 0.2 * x2, 0.5 * th2 * np.cos(th2 * y), -0.2 * x1],
                [th2 * w1, -th2 - 0.6 * y / (1 + y ** 2) ** 2, -th1 * np.sin(x2)],
                [-0.15 * y + 0.05 * th5, -0.15 * x1 + 0.05 * th5, -th3 - 0.08 * th4]]

    sol = solve_ivp(rhs, (t[0], t[-1]), [0.5, 1.0, 0.3], t_eval=t, method='LSODA', jac=jac,
                    rtol=1e-2, atol=1e-3)
    if not sol.success:
        raise RuntimeError(f'Integration failed: {sol.message}')
    return {'tvo': {'y2': sol.y[1].tolist()}, 'tio': {}}
