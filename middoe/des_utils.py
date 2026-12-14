#des_utils.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from middoe.iden_utils import _styled, _color, _LINESTYLES, _can_show
import logging
import sys
import pandas as pd
from typing import Dict, Any


def _slicer(x, index_dict, tlin, tv_ophi_forcedsamples, tv_ophi_sampling):
    r"""
    Slice optimisation decision vector into structured design variables.

    This function decodes the flat optimisation vector into physically meaningful
    design variables: time-invariant inputs, switching points (times and levels)
    for time-variant inputs, and sampling times for outputs. It handles shared
    sampling groups and merges free sampling times with forced sampling points.

    Parameters
    ----------
    x : list or np.ndarray
        Flat optimisation vector containing all design variables in the following order:
            1. Time-invariant input levels (normalised to [0, 1])
            2. Time-variant input levels for each segment (normalised)
            3. Switching times between segments (normalised to [0, 1])
            4. Free sampling times for outputs (normalised to [0, 1])
    index_dict : dict
        Dictionary with index mappings for different variable types:
            - 'ti' : dict[str, list[int]]
                Time-invariant input variable names mapped to their indices in x.
            - 'swps' : dict[str, list[int]]
                Switching point variable names (with suffixes 'l' for levels,
                't' for times) mapped to their indices in x.
            - 'st' : dict[str, list[int]]
                Sampling time variable names (output variables) mapped to their
                indices in x.
    tlin : np.ndarray
        Time grid (normalised, typically [0, 1]) used for snapping switching and
        sampling times to valid discretised values. This ensures all times align
        with the simulation grid.
    tv_ophi_forcedsamples : dict[str, list[float]]
        Dictionary of fixed (forced) sampling times for each output variable.
        Keys are output variable names, values are lists of normalised times.
        Forced times are typically at boundaries (e.g., [0.0, 1.0]).
    tv_ophi_sampling : dict[str, str]
        Mapping of output variables to their respective sampling synchronisation groups.
        Variables in the same group share identical sampling times.

    Returns
    -------
    ti : dict[str, float]
        Time-invariant input variables (normalised values).
    swps : dict[str, list[float]]
        Switching points for time-variant inputs:
            - Keys ending with 'l': level values (normalised).
            - Keys ending with 't': switching times (normalised, snapped to tlin).
    St : dict[str, list[float]]
        Sampling times for each output variable (normalised, snapped to tlin).
        Variables in the same synchronisation group have identical sampling times.

    Notes
    -----
    **Decision Variable Ordering**:
    The flat vector x is structured as:
        1. Time-invariant inputs (one value per variable)
        2. Time-variant levels (seg-1 values per variable, where seg = number of segments)
        3. Switching times (seg-2 values per variable, boundaries are fixed)
        4. Free sampling times (grouped by synchronisation)

    **Time Snapping**:
    Switching and sampling times are snapped to the nearest value in tlin to ensure
    consistency with the simulation grid. This prevents interpolation errors and
    ensures times are feasible for the solver.

    **Sampling Groups**:
    Outputs sharing a sampling group (same value in tv_ophi_sampling) use the same
    set of sampling times. This reduces decision variables and enforces synchronisation
    when measurements are taken simultaneously (e.g., multi-sensor instruments).

    **Forced Sampling**:
    Forced sampling times of each output are merged with the designed (shared) sampling
    times of its group, in time order; outputs of one group can have different forced
    samples.

    See Also
    --------
    _reporter : Scales and reports decoded design variables.
    _optimiser : Constructs index_dict and decision vector.

    Examples
    --------
    >>> x = [0.5, 0.3, 0.7, 0.2, 0.4, 0.6]  # Flat decision vector
    >>> index_dict = {
    ...     'ti': {'T_init': [0]},
    ...     'swps': {'u1l': [1, 2], 'u1t': [3]},
    ...     'st': {'y1': [4, 5]}
    ... }
    >>> tlin = np.linspace(0, 1, 101)
    >>> tv_ophi_forcedsamples = {'y1': [0.0, 1.0]}
    >>> tv_ophi_sampling = {'y1': 'group1'}
    >>> ti, swps, St = _slicer(x, index_dict, tlin, tv_ophi_forcedsamples, tv_ophi_sampling)
    """
    ti = {}
    for var, idx_list in index_dict['ti'].items():
        ti[var] = x[idx_list[0]]

    swps = {}
    for key, idx_list in index_dict['swps'].items():
        if key.endswith('l'):
            values = [x[i] for i in idx_list]
            values.append(values[-1])
            swps[key] = values
        elif key.endswith('t'):
            raw_times = [x[i] for i in idx_list]
            snapped = [float(tlin[np.argmin(np.abs(tlin - t))]) for t in raw_times]
            snapped = [0.0] + snapped + [1.0]
            swps[key] = snapped

    sampling_groups = {}
    for var, group in tv_ophi_sampling.items():
        sampling_groups.setdefault(group, []).append(var)

    St = {}
    processed_groups = set()
    for var, idx_list in index_dict['st'].items():
        group = tv_ophi_sampling[var]
        if group in processed_groups:
            continue

        shared_vars = sampling_groups[group]
        group_idx_lists = [index_dict['st'][v] for v in shared_vars]
        raw_times = [x[i] for i in group_idx_lists[0]]
        snapped = [float(tlin[np.argmin(np.abs(tlin - t))]) for t in raw_times]

        # the designed times are shared by the group; each output adds its own forced samples,
        # in time order
        for v in shared_vars:
            St[v] = sorted(snapped + [float(f) for f in tv_ophi_forcedsamples.get(v, [])])

        processed_groups.add(group)

    return ti, swps, St


def _reporter(phi, phit, swps, St, performance_metric_value, t, tv_ophi, ti_ophi,
              tv_iphi_vars, tv_iphi_max,
              ti_iphi_vars, ti_iphi_max,
              tf, design_criteria, round, pltshow, core_number):
    r"""
    Scale, visualise, and report optimised experimental design results.

    This function denormalises all design variables (inputs, switching points,
    sampling times) from the optimisation space [0, 1] to physical units, generates
    comprehensive visualisation plots, saves results to disk, and returns the
    scaled design for experimental execution.

    Parameters
    ----------
    phi : dict[str, float]
        Time-invariant input variables (normalised values from optimisation).
    phit : dict[str, np.ndarray or dict]
        Time-variant input profiles (normalised values). May be nested dictionaries
        for complex control structures.
    swps : dict[str, list[float]]
        Switching points for time-variant inputs (normalised):
            - Keys ending with 'l': level values.
            - Keys ending with 't': switching times.
    St : dict[str, list[float]] or list[float]
        Sampling times for output variables (normalised). Can be a dictionary
        (per-variable sampling) or a single list (shared sampling).
    performance_metric_value : float
        Value of the optimisation objective (e.g., det(FIM), T-optimality).
    t : np.ndarray or list[float]
        Normalised time vector used for simulation (typically [0, 1]).
    tv_ophi : dict[str, dict[str, np.ndarray]]
        Time-variant output predictions:
            - Outer keys: model/solver names.
            - Inner keys: output variable names.
            - Values: predicted trajectories over time.
    ti_ophi : dict[str, dict[str, float]]
        Time-invariant output predictions (terminal or steady-state values).
    tv_iphi_vars : list[str]
        Names of time-variant input variables.
    tv_iphi_max : list[float]
        Maximum (scaling) values for time-variant input variables.
    ti_iphi_vars : list[str]
        Names of time-invariant input variables.
    ti_iphi_max : list[float]
        Maximum (scaling) values for time-invariant input variables.
    tf : float
        Final time for denormalising time-related variables (in physical units, e.g., seconds).
    design_criteria : str
        Optimisation criterion used ('D', 'A', 'E', 'ME', 'HR', 'BFF').
    round : int
        Current experimental design round (for labelling and file naming).
    pltshow : bool
        If True, display plots interactively (in Jupyter/IPython environments).
    core_number : int
        Core/process identifier for parallel runs (for file naming).

    Returns
    -------
    phi : dict[str, list[float]]
        Scaled time-invariant input variables (denormalised, converted to lists).
    phit : dict[str, list or dict]
        Scaled time-variant input profiles (denormalised, converted to lists).
    swps : dict[str, list[float]]
        Scaled switching points (denormalised).
    St : dict[str, list[float]] or list[float]
        Scaled sampling times (denormalised).

    Notes
    -----
    **Denormalisation**:
    All normalised variables (range [0, 1]) are scaled back to physical units:
        - Levels: multiplied by corresponding max values.
        - Times: multiplied by tf.

    **Visualisation**:
    Two subplots are generated:
        1. Time-variant outputs with sampling times (vertical lines).
        2. Time-variant inputs with switching times (vertical lines).

    Each subplot supports multiple y-axes (twinx) for variables with different scales.

    **File Outputs**:
    Results are saved in a './design/' folder:
        - PNG plot: '{round} (round) by {core_number} core.png'
        - Excel file: '{round} (round) by {core_number} core.xlsx'

    The Excel file contains all time-series data, sampling times, and design variables.

    **Data Type Conversions**:
    All NumPy arrays are converted to lists for JSON serialisation and downstream
    compatibility with non-NumPy systems.

    See Also
    --------
    _plot_designs : Core plotting logic.
    _slicer : Decodes optimisation vector into design variables.

    Examples
    --------
    >>> phi, phit, swps, St = _reporter(
    ...     phi, phit, swps, St, pp_obj, t_values,
    ...     tv_ophi_dict, ti_ophi_dict,
    ...     tv_iphi_vars, tv_iphi_max,
    ...     ti_iphi_vars, ti_iphi_max,
    ...     tf, design_criteria, round, pltshow=True, core_number=0
    ... )
    """
    for var in ti_iphi_vars:
        if var in phi:
            max_val = ti_iphi_max[ti_iphi_vars.index(var)]
            phi[var] = np.array(phi[var]) * max_val

    def convert_or_scale_phit(data):
        """
        Recursively process tvi variables:
        - If data is a dict, recursively convert its elements.
        - If data is array-like, convert to NumPy array.
        """
        if isinstance(data, dict):
            return {k: convert_or_scale_phit(v) for k, v in data.items()}
        else:
            # Assume it's array-like, convert to NumPy array
            return np.array(data, dtype=float)

    for var in phit:
        phit[var] = convert_or_scale_phit(phit[var])

    for var in swps:
        if var.endswith('l'):  # Level scaling
            var_name = var[:-1]  # Remove 'l' to get the variable name
            if var_name in tv_iphi_vars:
                max_val = tv_iphi_max[tv_iphi_vars.index(var_name)]
                swps[var] = (np.array(swps[var]) * max_val).tolist()
        elif var.endswith('t'):  # Time scaling
            swps[var] = (np.array(swps[var]) * tf).tolist()

    for var in St:
        St[var] = (np.array(St[var]) * tf).tolist()

    t = np.array(t) * tf

    _plot_designs(phi, phit, swps, St, performance_metric_value, t,
                  tv_ophi, ti_ophi, design_criteria, round, core_number, pltshow)

    for var in phi:
        phi[var] = phi[var].tolist()

    def convert_phit_to_list(data):
        """
        Recursively convert NumPy arrays in tvi back to lists.
        """
        if isinstance(data, dict):
            return {k: convert_phit_to_list(v) for k, v in data.items()}
        elif isinstance(data, np.ndarray):
            return data.tolist()
        else:
            return data

    for var in phit:
        phit[var] = convert_phit_to_list(phit[var])

    return phi, phit, swps, St


def _plot_designs(phi, phit, swps, St, performance_metric, t,
                  tv_ophi, ti_ophi, design_criteria, round, core_number, pltshow):
    r"""
    Generate and save visualisation plots for MBDoE experimental designs.

    This function creates a two-panel figure showing:
        1. Time-variant output trajectories with sampling times.
        2. Time-variant input profiles with switching times.

    Results are saved as high-resolution PNG images and Excel files in a './design/' folder.

    Parameters
    ----------
    phi : dict[str, float or np.ndarray]
        Time-invariant input variables (denormalised).
    phit : dict[str, np.ndarray or dict]
        Time-variant input profiles (denormalised).
    swps : dict[str, list[float]]
        Switching points (times and levels, denormalised).
    St : dict[str, list[float]] or list[float]
        Sampling times (denormalised).
    performance_metric : float
        Optimisation objective value (e.g., det(FIM), T-optimality).
    t : np.ndarray
        Time vector (denormalised, physical units).
    tv_ophi : dict[str, dict[str, np.ndarray]]
        Time-variant output predictions (model -> variable -> trajectory).
    ti_ophi : dict[str, dict[str, float]]
        Time-invariant output predictions (model -> variable -> value).
    design_criteria : str
        Optimisation criterion ('D', 'A', 'E', 'ME', 'HR', 'BFF').
    round : int
        Current experimental design round.
    core_number : int
        Core identifier for parallel runs.
    pltshow : bool
        If True, display plot interactively (requires IPython environment).

    Notes
    -----
    **Plot Structure**:
        - **Subplot 1** (top): Time-variant outputs with sampling time markers.
        - **Subplot 2** (bottom): Time-variant inputs with switching time markers.

    Each subplot uses multiple y-axes (twinx) to accommodate variables with different
    scales. Colors and linestyles distinguish models and variables.

    **Performance Metric Mapping**:
        - 'HR', 'BFF' → "T-optimality" (model discrimination)
        - 'D', 'A', 'E', 'ME' → "PP-optimality" (parameter precision)

    **File Outputs**:
        - **PNG**: High-resolution plot (300 DPI) saved as '{round} (round) by {core_number} core.png'.
        - **Excel**: Tabular data (time, outputs, inputs, sampling times, switching points)
          saved as '{round} (round) by {core_number} core.xlsx'.

    **Annotations**:
        - Sampling times are marked as vertical dashed lines with time labels (top of subplot 1).
        - Switching times are marked as vertical dashed lines with time labels (bottom of subplot 2).

    **Color Scheme**:
        - Colors: ['k', 'b', 'r', 'c', 'm', 'y', 'g'] (cycled for variables).
        - Linestyles: ['-', '--', '-.', ':'] (cycled for models/solvers).

    See Also
    --------
    _reporter : Calls this function after denormalising variables.
    matplotlib.pyplot.subplots : Used for figure creation.
    pandas.DataFrame.to_excel : Saves tabular data.

    Examples
    --------
    >>> _plot_designs(
    ...     phi, phit, swps, St, 1.234e5, t_values,
    ...     tv_ophi_dict, ti_ophi_dict,
    ...     'D', round=1, core_number=0, pltshow=True
    ... )
    """
    # Figures are only saved here: this runs in the worker processes of a parallel design, where
    # nothing can be displayed. mbdoe_md/mbdoe_pp display the chosen core's figure afterwards
    # (des_opt['plt']=True), see _show_design_plot.
    design_folder = Path.cwd() / 'design'
    design_folder.mkdir(parents=True, exist_ok=True)
    filename_base = f"{round} (round) by {core_number} core"
    plot_filename = design_folder / f"{filename_base}.png"
    excel_filename = design_folder / f"{filename_base}.xlsx"
    try:
        _design_figure(phi, phit, swps, St, performance_metric, t, tv_ophi, ti_ophi,
                       design_criteria, round, core_number, plot_filename)
    except Exception as exc:   # a figure must never cost the design
        logger.warning(f"Design figure of round {round}, core {core_number} not drawn: {exc!r}")
        plt.close('all')

    # === Save data to Excel ===
    excel_data = {'time': t}
    for solver_name, solver_tv_ophi in tv_ophi.items():
        for var_name, y_values in solver_tv_ophi.items():
            excel_data[f'{solver_name}_{var_name}'] = y_values

    if isinstance(St, dict):
        for var_name, times in St.items():
            excel_data[f'Sampling_{var_name}'] = pd.Series(times)
    else:
        excel_data['Sampling'] = pd.Series(St)

    for var_name, values in phi.items():
        excel_data[f'phi_{var_name}'] = pd.Series(values)

    for var_name, values in phit.items():
        if isinstance(values, dict):
            for subname, subvals in values.items():
                excel_data[f'{var_name}_{subname}'] = subvals
        else:
            excel_data[f'tvi_{var_name}'] = values

    for var_name, sw_values in swps.items():
        excel_data[f'switch_{var_name}'] = pd.Series(sw_values)

    df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in excel_data.items()]))
    df.to_excel(excel_filename, index=False)


def _fmt_value(v):
    a = np.asarray(v, dtype=float).ravel()
    return ', '.join(f'{x:.4g}' for x in a) if a.size else str(v)


@_styled
def _design_figure(phi, phit, swps, St, performance_metric, t, tv_ophi, ti_ophi,
                   design_criteria, round, core_number, filename):
    """One panel per time-varying output (prediction of every model, sampling points on the
    curve) and one per time-varying input (switching times dotted); saved to ``filename``."""
    t = np.asarray(t, dtype=float).ravel()
    solvers = list(tv_ophi or {})
    out_vars = list(dict.fromkeys(v for sv in solvers for v in (tv_ophi[sv] or {})))
    in_items = []
    for var, val in (phit or {}).items():
        if isinstance(val, dict):
            in_items += [(var, f'{var} {sub}', v) for sub, v in val.items()]
        else:
            in_items.append((var, var, val))
    St_d = St if isinstance(St, dict) else {None: St}
    ratios = [2.6] * len(out_vars) + [1.3] * len(in_items)
    if not ratios:
        return
    fig, axes = plt.subplots(len(ratios), 1, sharex=True, squeeze=False,
                             figsize=(7.5, 1.7 + 0.6 * sum(ratios)), gridspec_kw={'height_ratios': ratios})
    axes = axes[:, 0]
    for k, var in enumerate(out_vars):
        ax, c = axes[k], _color(k)
        ts = np.asarray(St_d.get(var, St_d.get(None, [])) or [], dtype=float).ravel()
        for js, sv in enumerate(solvers):
            y = np.asarray((tv_ophi[sv] or {}).get(var, []), dtype=float).ravel()
            if y.size != t.size or not y.size:
                continue
            ax.plot(t, y, color=c, ls=_LINESTYLES[js % len(_LINESTYLES)],
                    label=f'model {sv}' if len(solvers) > 1 else 'model prediction')
            if js == 0 and ts.size:
                ax.plot(ts, np.interp(ts, t, y), 'o', ms=5, mfc='white', mec=c, mew=1.3, zorder=3,
                        label=f'sampling points ({ts.size})')
        ax.set_ylabel(var)
        ax.legend(loc='best')
    sw = swps if isinstance(swps, dict) else {}
    for k, (var, label, vals) in enumerate(in_items):
        ax, c = axes[len(out_vars) + k], _color(len(out_vars) + k)
        v = np.asarray(vals, dtype=float).ravel()
        if v.size == t.size:
            ax.plot(t, v, color=c)
        for s_time in np.asarray(sw.get(f'{var}t', []), dtype=float).ravel():
            ax.axvline(s_time, color=c, ls=':', lw=0.9)
        ax.set_ylabel(f'{label}\n(input)')
        ax.margins(y=0.15)
    axes[-1].set_xlabel('time  (dotted: switching times of the inputs)' if sw else 'time')
    kind = ('MBDoE-MD' if design_criteria in ('HR', 'BFF') else
            'MBDoE-PP' if design_criteria in ('A', 'D', 'E', 'ME') else 'design')
    try:
        obj = f'{float(np.ravel(performance_metric)[0]):.5g}'
    except (TypeError, ValueError, IndexError):
        obj = str(performance_metric)
    title = f'Round {round}, core {core_number}: {kind}, {design_criteria}-criterion = {obj}'
    if phi:
        title += '\ntime-invariant inputs: ' + ', '.join(f'{k} = {_fmt_value(v)}' for k, v in phi.items())
    ti_txt = [f'{var} ({sv}) = {_fmt_value(val)}' for sv, d in (ti_ophi or {}).items()
              for var, val in (d or {}).items()]
    if ti_txt:
        title += '\npredicted time-invariant outputs: ' + ', '.join(ti_txt)
    fig.suptitle(title)
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(filename, bbox_inches='tight')
    plt.close(fig)


def _show_design_plot(round, core_number):
    """Display the saved design figure of the chosen core (main process, des_opt['plt']=True)."""
    path = Path.cwd() / 'design' / f"{round} (round) by {core_number} core.png"
    print(f"Design figure: {path}")
    if not path.exists() or not _can_show():
        return
    img = plt.imread(str(path))
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 200, h / 200), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis('off')
    plt.show()
    plt.close(fig)


def _get_var_info(var, var_groups):
    r"""
    Retrieve group and index information for a variable from grouped variable definitions.

    This utility function searches through grouped variable dictionaries to find
    which group a variable belongs to and its position within that group.

    Parameters
    ----------
    var : str
        Variable name to search for.
    var_groups : dict[str, dict]
        Dictionary of variable groups. Each group contains:
            - 'vars' : list[str]
                List of variable names in the group.
            - Additional metadata (e.g., bounds, constraints).

    Returns
    -------
    group_key : str
        The key of the group containing the variable.
    index : int
        Zero-based index of the variable within its group's 'vars' list.

    Raises
    ------
    ValueError
        If the variable is not found in any group.

    Notes
    -----
    This function is typically used for model discrimination (MBDoE-MD) when
    variables are grouped by synchronisation or sampling constraints.

    See Also
    --------
    _slicer : Uses variable grouping information.

    Examples
    --------
    >>> var_groups = {
    ...     'group1': {'vars': ['y1', 'y2'], 'constraint': 'sync'},
    ...     'group2': {'vars': ['y3'], 'constraint': 'independent'}
    ... }
    >>> group, idx = _get_var_info('y2', var_groups)
    >>> print(group, idx)
    group1 1
    """
    for group_key, group_data in var_groups.items():
        if var in group_data["vars"]:
            i = group_data["vars"].index(var)
            return group_key, i
    raise ValueError(f"Variable '{var}' not found in any var list!")


def configure_logger(name=None, level=logging.INFO):
    r"""
    Configure a logger with standard output formatting for MBDoE operations.

    This function creates or reconfigures a logger with a consistent format and
    ensures output is directed to stdout (not stderr). Existing handlers are
    removed to prevent duplicate log messages.

    Parameters
    ----------
    name : str, optional
        Logger name. If None, returns the root logger (default: None).
    level : int, optional
        Logging level (default: logging.INFO).
        Common levels:

            - logging.DEBUG (10): Detailed diagnostic information.
            - logging.INFO (20): General informational messages.
            - logging.WARNING (30): Warning messages.
            - logging.ERROR (40): Error messages.
            - logging.CRITICAL (50): Critical errors.

    Returns
    -------
    logger : logging.Logger
        Configured logger instance.

    Notes
    -----
    **Handler Configuration**:
        - A StreamHandler is attached to sys.stdout (not sys.stderr).
        - Format: '%(levelname)s: %(message)s' (e.g., "INFO: Optimisation started").

    **Handler Clearing**:
        If the logger already has handlers, they are removed before adding a new one.
        This prevents duplicate messages when the function is called multiple times.

    **Propagation**:
        Logger propagation is disabled (logger.propagate = False) to prevent messages
        from being passed to parent loggers.

    See Also
    --------
    logging.getLogger : Standard library logger retrieval.
    logging.StreamHandler : Standard library stream handler.

    Examples
    --------
    >>> logger = configure_logger('mbdoe', level=logging.DEBUG)
    >>> logger.info("Starting optimisation")
    INFO: Starting optimisation

    >>> logger.debug("Current objective value: 1.234e5")
    DEBUG: Current objective value: 1.234e5
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to prevent duplication
    if logger.hasHandlers():
        logger.handlers.clear()

    # Add a handler that goes to stdout (not stderr)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(levelname)s: %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    logger.propagate = False
    return logger


def _write_final_results_txt(
    round_num: int,
    core_number: int,
    design_decisions: Dict[str, Any],
    pp_obj: float,
) -> None:
    """
    Write a short text summary of the final winning design.

    File name: design/roundXX_final_results.txt
    """
    design_folder = Path.cwd() / "design"
    design_folder.mkdir(parents=True, exist_ok=True)

    filename = design_folder / f"round{round_num:02d}_final_results.txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"Round: {round_num}\n")
        f.write(f"Winning core: {core_number}\n")
        f.write(f"pp_obj: {pp_obj:.6e}\n\n")

        # Very short design summary
        f.write("tii (time-invariant inputs):\n")
        f.write(repr(design_decisions.get("tii", {})) + "\n\n")

        f.write("tvi (time-variant inputs):\n")
        f.write(repr(design_decisions.get("tvi", {})) + "\n\n")

        f.write("swps (switching times):\n")
        f.write(repr(design_decisions.get("swps", {})) + "\n\n")

        f.write("St (sampling times):\n")
        f.write(repr(design_decisions.get("St", {})) + "\n")



# ---------------------------------------------------------------------------
# Shared helpers for des_pp / des_md: option validation, parameter scaling,
# measurement sigma, prior information and sampling-time constraints.
# ---------------------------------------------------------------------------

#: Paper-era keys for ``des_opt['meth']`` (valid until git commit b1c8613),
#: accepted as aliases of the current names.
_DES_METH_ALIASES = {'L': 'PS', 'G': 'DE', 'GL': 'DEPS'}
_DES_METHODS = ('PS', 'DE', 'DEPS')
_PP_CRITERIA = ('D', 'A', 'E', 'ME', 'ORB', 'SEM')
_MD_CRITERIA = ('HR', 'BFF')
_ERRT_VALUES = ('abs', 'rel')


def _validate_des_inputs(des_opt, system, models, kind):
    r"""
    Validate the MBDoE inputs and return a working copy of ``des_opt``.

    The user's ``des_opt`` is not modified: defaults and the alias mapping are
    written into a shallow copy only.

    Parameters
    ----------
    des_opt : dict
        Design settings of :func:`middoe.des_pp.mbdoe_pp` (``kind='pp'``) or
        :func:`middoe.des_md.mbdoe_md` (``kind='md'``).
    system : dict
        System definition (only ``errt``, ``sigma_floor`` and ``t_d`` are checked).
    models : dict
        Model definitions (``can_m`` and ``theta`` are checked).
    kind : {'pp', 'md'}
        Which design routine is being configured.

    Returns
    -------
    dict
        Shallow copy of ``des_opt`` with ``meth`` mapped to 'PS'/'DE'/'DEPS'
        (default 'PS'; paper-era aliases 'L'->'PS', 'G'->'DE', 'GL'->'DEPS')
        and, for PP, ``priors`` (default False) and ``conv_rep`` (default False).

    Raises
    ------
    ValueError
        Unknown criterion (``pp_ob``/``md_ob``) or ``meth``; ``eps`` missing, None,
        non-numeric or not positive; unknown ``errt``; non-positive ``sigma_floor``;
        non-scalar ``t_d``; a zero or non-finite nominal parameter.
    """
    if not isinstance(des_opt, dict):
        raise TypeError("des_opt must be a dict")
    opt = dict(des_opt)

    if kind == 'pp':
        ob_key, valid = 'pp_ob', _PP_CRITERIA
    elif kind == 'md':
        ob_key, valid = 'md_ob', _MD_CRITERIA
    else:
        raise ValueError(f"kind must be 'pp' or 'md', got {kind!r}")
    crit = opt.get(ob_key)
    if crit not in valid:
        raise ValueError(f"des_opt['{ob_key}'] = {crit!r} is not supported; valid values are {list(valid)}.")

    meth = opt.get('meth', 'PS')
    meth = _DES_METH_ALIASES.get(meth, meth)
    if meth not in _DES_METHODS:
        raise ValueError(
            f"des_opt['meth'] = {opt.get('meth')!r} is not supported; valid values are {list(_DES_METHODS)} "
            f"(aliases {_DES_METH_ALIASES})."
        )
    opt['meth'] = meth

    eps = opt.get('eps')
    try:
        eps_ok = eps is not None and not isinstance(eps, bool) and np.isfinite(float(eps)) and float(eps) > 0
    except (TypeError, ValueError):
        eps_ok = False
    if not eps_ok:
        raise ValueError(
            f"des_opt['eps'] = {eps!r} is not valid: give a positive finite float, the finite-difference "
            f"step in normalised parameter units (e.g. 1e-3). Automatic selection (eps=None) is not supported."
        )

    if kind == 'pp':
        opt.setdefault('priors', False)
        opt.setdefault('conv_rep', False)

    _check_errt(system)
    _dead_time(system)
    for sv in models.get('can_m', []):
        _theta_scaling(models['theta'][sv], name=sv)
    # The design normalises every input by its maximum (x = u / max, bounds [min/max, 1]) and
    # the level offset by the same maximum (offl / max): that needs max > 0 and min <= max.
    for grp in ('tvi', 'tii'):
        for var, spec in (system.get(grp) or {}).items():
            try:
                mx, mn = float(spec['max']), float(spec['min'])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"system['{grp}']['{var}'] needs numeric 'min' and 'max' for the design.")
            if not (np.isfinite(mx) and np.isfinite(mn) and mx > 0 and mn <= mx):
                raise ValueError(
                    f"system['{grp}']['{var}']: min={mn!r}, max={mx!r}. The design scales the input by its "
                    f"maximum, so 'max' must be finite and > 0 and 'min' <= 'max' (use units or an offset "
                    f"that make the maximum positive, e.g. K instead of degC).")
    return opt


def _dead_time(system):
    r"""Return the scalar dead time ``system['t_d']`` (default 0.0); raise if it is not a scalar."""
    t_d = system.get('t_d', 0.0)
    if t_d is None:
        return 0.0
    if np.ndim(t_d) != 0:
        raise ValueError(f"system['t_d'] must be a scalar (dead time in time units), got {t_d!r}.")
    return float(t_d)


def _theta_scaling(theta, name=None):
    r"""
    Return the normalisation of a nominal parameter vector.

    Parameters are written as theta = thetac * x with thetac = |theta| and the
    nominal point x0 = sign(theta), so negative nominal values keep their sign.

    Returns
    -------
    thetac : list[float]
        Absolute nominal values.
    x0 : np.ndarray
        Signs of the nominal values (+1/-1).

    Raises
    ------
    ValueError
        If any nominal value is zero or not finite.
    """
    th = np.asarray(theta, dtype=float).ravel()
    if th.size and (np.any(th == 0.0) or not np.all(np.isfinite(th))):
        label = f"models['theta']['{name}']" if name is not None else "theta"
        raise ValueError(
            f"{label} = {list(th)} contains a zero or non-finite value. The design normalises "
            f"theta = |theta_nominal| * x, so every nominal value must be finite and non-zero."
        )
    return list(np.abs(th)), np.sign(th)


def _check_errt(system):
    r"""Validate the system-level and per-response ``errt`` keys and ``sigma_floor``."""
    errt_sys = system.get('errt', 'abs')
    if errt_sys not in _ERRT_VALUES:
        raise ValueError(f"system['errt'] = {errt_sys!r}; valid values are {list(_ERRT_VALUES)}.")
    for grp in ('tvo', 'tio'):
        for var, spec in (system.get(grp) or {}).items():
            errt = (spec or {}).get('errt', errt_sys)
            if errt not in _ERRT_VALUES:
                raise ValueError(f"system['{grp}']['{var}']['errt'] = {errt!r}; valid values are {list(_ERRT_VALUES)}.")
    floor = system.get('sigma_floor', 1e-6)
    try:
        floor_ok = np.isfinite(float(floor)) and float(floor) > 0
    except (TypeError, ValueError):
        floor_ok = False
    if not floor_ok:
        raise ValueError(f"system['sigma_floor'] = {floor!r} must be a positive float.")
    missing = []
    for grp in ('tvo', 'tio'):
        for var, spec in (system.get(grp) or {}).items():
            spec = spec or {}
            if not spec.get('meas', True):
                continue
            try:
                ok = np.isfinite(float(spec.get('unc'))) and float(spec.get('unc')) > 0
            except (TypeError, ValueError):
                ok = False
            if not ok:
                missing.append(var)
    if missing:
        import warnings
        warnings.warn(f"No valid system 'unc' for the measured outputs {missing}: the design assumes "
                      f"sigma = 1 (in each output's own units) for them, which weights the outputs "
                      f"arbitrarily. Give each measured output its measurement standard deviation "
                      f"in system['tvo'|'tio'][name]['unc'].")


def _sigma_y(system, var, y_hat, grp='tvo'):
    r"""
    Measurement standard deviation of response ``var`` at the predictions ``y_hat``.

    ``errt = system[grp][var].get('errt', system.get('errt', 'abs'))``:

    - ``'abs'``: sigma = ``unc`` (absolute standard deviation);
    - ``'rel'``: sigma = ``unc * |y_hat|``, floored at ``system.get('sigma_floor', 1e-6)``.

    A missing, None or NaN ``unc`` falls back to 1.0 (previous behaviour; ``_check_errt``
    warns about it).

    Returns
    -------
    np.ndarray
        Standard deviations with the shape of ``y_hat``.
    """
    spec = (system.get(grp) or {}).get(var) or {}
    unc = spec.get('unc', 1.0)
    if unc is None or np.isnan(unc):
        unc = 1.0
    errt = spec.get('errt', system.get('errt', 'abs'))
    y = np.asarray(y_hat, dtype=float)
    if errt == 'abs':
        return np.full(y.shape, float(unc))
    if errt == 'rel':
        floor = float(system.get('sigma_floor', 1e-6))
        return np.maximum(float(unc) * np.abs(y), floor)
    raise ValueError(f"errt = {errt!r} for response '{var}'; valid values are {list(_ERRT_VALUES)}.")


def _theta_cov_x(V, thetac, free_idx):
    r"""
    Convert a physical parameter covariance to normalised units, reduced to the free parameters.

    V_x = V_phys[free, free] / outer(|thetac|, |thetac|)[free, free]. ``V`` may be given for all
    parameters or for the free parameters only. Returns None when ``V`` is None.
    """
    if V is None:
        return None
    V = np.asarray(V, dtype=float)
    free_idx = list(free_idx)
    n_free, n_tot = len(free_idx), len(thetac)
    if V.shape == (n_free, n_free):
        V_red = V
    elif V.shape == (n_tot, n_tot):
        V_red = V[np.ix_(free_idx, free_idx)]
    else:
        raise ValueError(f"V_matrix shape {V.shape} doesn't match either free params ({n_free}) or total params ({n_tot})")
    thc = np.abs(np.asarray(thetac, dtype=float))[free_idx]
    return V_red / np.outer(thc, thc)


def _prior_information(V, thetac, free_idx, rel_alpha=1e-8):
    r"""
    Prior information matrix Mp = inv(V_x + alpha*I) in normalised parameter units.

    The regularisation is relative to each diagonal element,
    ``V_x + rel_alpha * diag(diag(V_x))`` (falling back to ``rel_alpha * trace(V_x)/n``
    for a zero diagonal element), so it stays negligible whatever the parameter units.
    A single ``alpha = rel_alpha * trace(V_x)/n`` is not enough: the diagonal of V_x can
    span many orders of magnitude (e.g. 6e-8 and 6 for thetac = [500, 0.02]), and the
    small variances would then be biased by tens of percent. Returns None when there
    is no ``V`` (no V means no prior).
    """
    V_x = _theta_cov_x(V, thetac, free_idx)
    if V_x is None:
        return None
    n = V_x.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    d = np.diag(V_x).copy()
    fallback = np.trace(V_x) / n
    d[d <= 0] = fallback if fallback > 0 else 1.0
    return np.linalg.inv(V_x + rel_alpha * np.diag(d))

def _snap_to_grid(v, tlin):
    r"""Snap a normalised time to the nearest node of ``tlin`` (same rule as :func:`_slicer`)."""
    return float(tlin[np.argmin(np.abs(tlin - v))])


def _sampling_gaps(tv_ophi_offsett, tf, t_r):
    r"""
    Minimum normalised gap per response: max(offt, t_r)/tf.

    ``tv_ophi_offsett`` is already offt/tf. The t_r term is one grid step of the
    simulation grid (1/(nodes-1), equal to t_r/tf when tf/t_r is an integer), so a
    zero ``offt`` can no longer let two samples fall on the same node.
    """
    nodes = int(round(tf / t_r)) + 1
    step = 1.0 / (nodes - 1) if nodes > 1 else 1.0
    return [max(float(o), step) for o in tv_ophi_offsett]


# ----------------------------------------------------------------------------------------------
# Design encoding
# ----------------------------------------------------------------------------------------------
# The optimiser searches a vector u in [0, 1]^n; _DesignEncoding.decode(u) turns it into the
# design vector x read by _slicer (time-invariant inputs, input levels, switching times, free
# sampling times, all normalised). Every x it returns meets every design constraint, so the
# optimiser needs no constraint handling:
#   - input levels stay within [min, max]; consecutive levels differ by at least offl, rising
#     ('inc'), falling ('dec') or either way ('rel');
#   - switching times lie on the simulation grid, at least offt apart, with at least offt
#     between the start of the run and the first switch and between the last switch and the
#     end (offt rounded up to whole grid steps);
#   - sampling times lie on the grid, at least max(offt, t_r) apart, and at least that far from
#     every forced sample of their group.
# Ordered times and monotone levels use stick-breaking: the free room (span minus the minimum
# gaps) is split into one more part than there are points, each u_j taking a share of what is
# left; with u uniform, the split is uniform over all possible splits.

def _check_group_samples(tv_ophi_vars, tv_ophi_seg, tv_ophi_sampling, tv_ophi_forcedsamples):
    r"""
    Outputs of a sampling group share their designed sampling times; each output's forced samples
    count among its ``sp`` samples, so ``sp`` minus the number of forced samples must be the same
    for every output of a group. Raises ValueError otherwise.
    """
    n_free = {}
    for v, seg in zip(tv_ophi_vars, tv_ophi_seg):
        g = tv_ophi_sampling[v]
        k = int(seg) - len(tv_ophi_forcedsamples.get(v, []))
        if k < 0:
            raise ValueError(
                f"Design output '{v}': {len(tv_ophi_forcedsamples[v])} forced samples ('samp_f') but "
                f"only {seg} samples ('sp'). Raise 'sp' or remove forced samples.")
        if g in n_free and n_free[g] != k:
            members = [w for w in tv_ophi_vars if tv_ophi_sampling[w] == g]
            raise ValueError(
                f"Design outputs {members} share their designed sampling times (group '{g}'), so 'sp' "
                "minus the number of forced samples ('samp_f') must be the same for each of them "
                "(forced samples themselves may differ).")
        n_free[g] = k
    return n_free


def _stick_shares(u):
    r"""Cumulative shares (non-decreasing, in [0, 1]) of the free room for len(u) points."""
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    n = len(u)
    rem, parts = 1.0, np.zeros(n)
    for j in range(n):
        take = rem * (1.0 - (1.0 - u[j]) ** (1.0 / (n - j)))
        parts[j] = take
        rem -= take
    return np.clip(np.cumsum(parts), 0.0, 1.0)


def _stick_grid(u, a, b, m):
    r"""len(u) integers in [a, b], consecutive ones at least m apart (a, b, m integers)."""
    n = len(u)
    if n == 0:
        return np.zeros(0, dtype=int)
    room = (b - a) - (n - 1) * m
    offs = np.floor(room * _stick_shares(u) + 0.5).astype(int)       # round half up
    return a + m * np.arange(n) + np.clip(offs, 0, room)


def _stick_levels(u, lo, hi, d):
    r"""len(u) increasing levels in [lo, hi], consecutive ones at least d apart."""
    n = len(u)
    if n == 0:
        return np.zeros(0)
    room = max((hi - lo) - (n - 1) * d, 0.0)
    return np.minimum(lo + d * np.arange(n) + room * _stick_shares(u), hi)


def _pick(v, intervals):
    r"""Point at fraction v of the total length of a union of closed intervals."""
    intervals = [(a, b) for a, b in intervals if b >= a]
    total = sum(b - a for a, b in intervals)
    if total <= 0.0:
        return intervals[0][0]
    s = float(np.clip(v, 0.0, 1.0)) * total
    for a, b in intervals:
        if s <= b - a:
            return a + s
        s -= b - a
    return intervals[-1][1]


def _intersect(A, B):
    out = []
    for a1, b1 in A:
        for a2, b2 in B:
            lo, hi = max(a1, a2), min(b1, b2)
            if hi >= lo:
                out.append((lo, hi))
    return out


def _rel_levels(u, lo, hi, d):
    r"""
    Levels in [lo, hi] with every step at least d, up or down ('rel').

    Each level is placed in the zone allowed by the previous one, [lo, p-d] U [p+d, hi]. When
    hi - lo < 2d some levels would leave no room for the next one, so levels other than the last
    are also kept in the set with room, [lo, hi-d] U [lo+d, hi].
    """
    n = len(u)
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.array([lo + float(np.clip(u[0], 0, 1)) * (hi - lo)])
    room = [(lo, hi)] if hi - d >= lo + d else [(lo, hi - d), (lo + d, hi)]
    out = [_pick(u[0], room)]
    for j in range(1, n):
        p = out[-1]
        zone = [(lo, p - d), (p + d, hi)]
        if j < n - 1:
            zone = _intersect(zone, room)
        out.append(_pick(u[j], zone))
    return np.array(out)


class _DesignEncoding:
    r"""
    Map u in [0, 1]^n to a design vector x that meets every design constraint (see above).

    Raises ValueError when the constraints cannot all be met (too many levels, switches or
    samples for the room available), naming the input or output concerned.
    """

    def __init__(self, n_x, index_dict, ti_iphi_vars, ti_iphi_min, ti_iphi_max,
                 tv_iphi_vars, tv_iphi_min, tv_iphi_max, tv_iphi_const, tv_iphi_offsett,
                 tv_iphi_offsetl, tv_ophi_vars, tv_ophi_offsett, tv_ophi_sampling,
                 tv_ophi_forcedsamples, tf, ti, t_r):
        import math
        self.n = int(n_x)
        nodes = int(round(tf / t_r)) + 1
        self.step = 1.0 / (nodes - 1)
        self.tlin = np.linspace(0, 1, nodes)
        last = nodes - 1
        lo_i = math.ceil((ti / tf) / self.step - 1e-9)                  # dead time t_d at both ends
        hi_i = math.floor((1 - ti / tf) / self.step + 1e-9)

        self.ti_parts = [(index_dict['ti'][name][0], mn / mx)
                         for name, mn, mx in zip(ti_iphi_vars, ti_iphi_min, ti_iphi_max)]

        self.levels, self.times = [], []
        for i, name in enumerate(tv_iphi_vars):
            idx = list(index_dict['swps'][name + 'l'])
            lo, d, const = tv_iphi_min[i] / tv_iphi_max[i], float(tv_iphi_offsetl[i]), tv_iphi_const[i]
            offl_abs = float(tv_iphi_offsetl[i]) * tv_iphi_max[i]
            k = len(idx)
            if k > 1 and const in ('inc', 'dec') and (1.0 - lo) - (k - 1) * d < -1e-12:
                raise ValueError(
                    f"Design input '{name}': {k} levels that {'rise' if const == 'inc' else 'fall'} by "
                    f"at least offl={offl_abs:g} do not fit between min and max. "
                    "Lower 'stps' or 'offl', or widen [min, max].")
            if k > 1 and const == 'rel' and (1.0 - lo) < d - 1e-12:
                raise ValueError(
                    f"Design input '{name}': offl={offl_abs:g} is larger than max - min, so the level "
                    "can never change. Lower 'offl' or widen [min, max].")
            self.levels.append((idx, lo, d, const))

            tidx = list(index_dict['swps'][name + 't'])
            m = max(1, math.ceil(tv_iphi_offsett[i] / self.step - 1e-9))
            a, b = max(lo_i, m), min(hi_i, last - m)
            if tidx and (b - a) - (len(tidx) - 1) * m < 0:
                raise ValueError(
                    f"Design input '{name}': {len(tidx)} switching times at least "
                    f"offt={tv_iphi_offsett[i] * tf:g} apart (and from the start and end of the run) "
                    "do not fit in the batch time. Lower 'stps' or 'offt'.")
            self.times.append((tidx, a, b, m))

        gaps = _sampling_gaps(tv_ophi_offsett, tf, t_r)
        groups = {}
        for var in tv_ophi_vars:
            groups.setdefault(tv_ophi_sampling[var], []).append(var)
        self.samples = []
        for members in groups.values():
            sidx = list(index_dict['st'].get(members[0], []))
            if not sidx:
                continue
            gap = max(gaps[tv_ophi_vars.index(v)] for v in members)
            m = max(1, math.ceil(gap / self.step - 1e-9))
            # the designed times are shared: they keep clear of every member's forced samples
            forced = [float(f) for v in members for f in tv_ophi_forcedsamples.get(v, [])]
            allowed = np.array([k for k in range(lo_i, hi_i + 1)
                                if all(abs(k * self.step - f) >= gap - 1e-12 for f in forced)], dtype=int)
            if len(allowed) == 0 or (len(allowed) - 1) - (len(sidx) - 1) * m < 0:
                raise ValueError(
                    f"Design output(s) {members}: {len(sidx)} free sampling times at least "
                    f"{gap * tf:g} apart (and that far from the forced samples) do not fit in the "
                    "batch time. Lower 'sp' or 'offt', or remove forced samples.")
            self.samples.append((sidx, allowed, m))

    def decode(self, u):
        u = np.asarray(u, float)
        x = np.zeros(self.n)
        for j, lo in self.ti_parts:
            x[j] = lo + float(np.clip(u[j], 0, 1)) * (1.0 - lo)
        for idx, lo, d, const in self.levels:
            if not idx:
                continue
            if const == 'rel':
                x[idx] = _rel_levels(u[idx], lo, 1.0, d)
            else:
                lv = _stick_levels(u[idx], lo, 1.0, d)
                x[idx] = lv if const == 'inc' else lv[::-1]
        for tidx, a, b, m in self.times:
            if tidx:
                x[tidx] = _stick_grid(u[tidx], a, b, m) * self.step
        for sidx, allowed, m in self.samples:
            pos = _stick_grid(u[sidx], 0, len(allowed) - 1, m)
            x[sidx] = allowed[pos] * self.step
        return x

    def violations(self, x, tol=1e-9):
        r"""List of the design constraints that x breaks (empty when it meets them all)."""
        x = np.asarray(x, float)
        out = []
        for j, lo in self.ti_parts:
            if not (lo - tol <= x[j] <= 1 + tol):
                out.append(f'time-invariant input {j} outside [min, max]')
        for idx, lo, d, const in self.levels:
            lv = x[idx]
            if np.any(lv < lo - tol) or np.any(lv > 1 + tol):
                out.append(f'levels {idx} outside [min, max]')
            st = np.diff(lv) * (-1 if const == 'dec' else 1)
            if len(st) and (np.min(np.abs(st) if const == 'rel' else st) < d - tol):
                out.append(f'levels {idx}: a step smaller than offl')
        for tidx, a, b, m in self.times:
            if not tidx:
                continue
            k = np.array([int(round(_snap_to_grid(t, self.tlin) / self.step)) for t in x[tidx]])
            if k[0] < a or k[-1] > b or np.any(np.diff(k) < m):
                out.append(f'switching times {tidx}: closer than offt to each other or to the ends')
        for sidx, allowed, m in self.samples:
            k = np.array([int(round(_snap_to_grid(t, self.tlin) / self.step)) for t in x[sidx]])
            if np.any(np.diff(np.sort(k)) < m) or not np.all(np.isin(k, allowed)):
                out.append(f'sampling times {sidx}: closer than the minimum gap')
        return out


def _initial_sample_u(n_var, n):
    r"""``n`` starting points in [0, 1]^n_var: the centre plus ``n - 1`` Latin-hypercube points."""
    from scipy.stats import qmc
    # seeded from NumPy's global generator, so np.random.seed() makes a design reproducible
    rest = qmc.LatinHypercube(d=n_var, seed=np.random.randint(2 ** 31 - 1)).random(max(int(n) - 1, 1))
    return np.vstack([np.full((1, n_var), 0.5), rest])


# ----------------------------------------------------------------------------------------------
# Simulation reuse during a design search
# ----------------------------------------------------------------------------------------------
# The simulation of a candidate design depends on its inputs (levels, switching times,
# time-invariant inputs), the parameters and the model, not on its sampling times, which only
# pick rows of the simulated profiles. During one design search, results are kept and reused
# when the same simulation is asked for again, e.g. when only the sampling times have changed.

_SIM_MEMO = {}
_SIM_MEMO_MAX = 4000


def _memo_key(v):
    if isinstance(v, dict):
        return tuple((k, _memo_key(v[k])) for k in sorted(v))
    if isinstance(v, (list, tuple, np.ndarray)):
        return tuple(float(z) for z in np.ravel(np.asarray(v, dtype=float)))
    return v


def _sim_memo_clear():
    _SIM_MEMO.clear()


def _simula_memo(simula_func, t_values, swps_data, ti_data, phisc, phitsc, tsc, theta, thetac,
                 cvp, extra, solver_name, system, models):
    r"""``simula_func(...)``, with the result reused for a repeated call within one design search."""
    import copy
    try:
        key = (solver_name, len(t_values), float(t_values[0]), float(t_values[-1]),
               _memo_key(swps_data), _memo_key(ti_data), _memo_key(theta), _memo_key(thetac),
               _memo_key(cvp), _memo_key(phisc), _memo_key(phitsc), float(tsc))
    except (TypeError, ValueError):
        key = None
    if key is not None and key in _SIM_MEMO:
        return copy.deepcopy(_SIM_MEMO[key])
    res = simula_func(t_values, swps_data, ti_data, phisc, phitsc, tsc, theta, thetac,
                      cvp, extra, solver_name, system, models)
    if key is not None:
        if len(_SIM_MEMO) >= _SIM_MEMO_MAX:
            _SIM_MEMO.pop(next(iter(_SIM_MEMO)))
        _SIM_MEMO[key] = copy.deepcopy(res)
    return res
