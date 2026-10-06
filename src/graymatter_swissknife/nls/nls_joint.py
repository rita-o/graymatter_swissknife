"""Joint nonlinear fitting for water and metabolite diffusion signals.

Joint models provide parameter bounds, ``get_residuals`` and ``get_signals``.
Models that set ``ordered_diffusivity_indices`` use SLSQP to enforce the
corresponding higher-than-lower diffusivity constraint; other models use
bounded nonlinear least squares.
"""

import logging

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm
from scipy.optimize import least_squares, minimize


def _initial_point(initial, bounds, ordered_indices):
    lower_bounds = bounds[:, 0]
    upper_bounds = bounds[:, 1]
    if np.any(lower_bounds > upper_bounds):
        raise ValueError("Joint parameter lower bounds must not exceed upper bounds.")

    if initial is None:
        point = np.random.uniform(lower_bounds, upper_bounds)
    else:
        point = np.asarray(initial, dtype=float).copy()
        if point.shape != lower_bounds.shape:
            raise ValueError(
                f"Expected an initial vector of shape {lower_bounds.shape}; "
                f"got {point.shape}."
            )
        if not np.all(np.isfinite(point)):
            raise ValueError("Joint-fit initialization contains non-finite values.")
        point = np.clip(point, lower_bounds, upper_bounds)

    if ordered_indices is not None:
        higher_index, lower_index = ordered_indices
        if upper_bounds[higher_index] < lower_bounds[lower_index]:
            raise ValueError(
                "Joint diffusivity bounds do not permit the required ordering."
            )
        if point[higher_index] < point[lower_index]:
            common_lower = max(
                lower_bounds[higher_index],
                lower_bounds[lower_index],
            )
            common_upper = min(
                upper_bounds[higher_index],
                upper_bounds[lower_index],
            )
            if common_lower > common_upper:
                raise ValueError(
                    "Joint diffusivity bounds do not permit the required ordering."
                )
            shared_start = np.clip(
                0.5 * (point[higher_index] + point[lower_index]),
                common_lower,
                common_upper,
            )
            point[higher_index] = shared_start
            point[lower_index] = shared_start

    return point


def nls_loop(
    joint_model,
    target_water,
    target_metab,
    acq_param_water,
    acq_param_metab,
    initial_gt_joint,
    param_lim=None,
    sigma_water=1.0,
    sigma_metab=1.0,
    water_weight=1.0,
    metabolite_weight=1.0,
    normalize_by_n=True,
):
    """
    Non-linear least squares algorithm for a single ground truth.
    :param target_signal: signal for all b-values (shells) and diffusion times (Deltas)
    :param microstruct_model: microstructure model
    :param acq_param: acquisition parameters
    :param nls_param_lim: bounds for the estimation in the non-linear least squares algorithm
    :param initial_gt: the initial ground truth to start the optimization from. If None, random initializations are used.
    :return: x_sol: estimated ground truth
    :return: x_0: initial ground truth
    """
    
    bounds = np.asarray(
        joint_model.param_lim if param_lim is None else param_lim,
        dtype=float,
    )
    if bounds.shape != (joint_model.n_params, 2):
        raise ValueError(
            f"Expected parameter limits with shape "
            f"({joint_model.n_params}, 2); got {bounds.shape}."
        )
    lower_bounds = bounds[:, 0]
    upper_bounds = bounds[:, 1]
    ordered_indices = getattr(joint_model, "ordered_diffusivity_indices", None)
    x_0 = _initial_point(initial_gt_joint, bounds, ordered_indices)

    residual_args = (
            target_water,
            target_metab,
            acq_param_water,
            acq_param_metab,
            sigma_water,
            sigma_metab,
            water_weight,
            metabolite_weight,
            normalize_by_n,
    )
    residual_fun = lambda x: joint_model.get_residuals(x, *residual_args)

    if ordered_indices is not None:
        higher_index, lower_index = ordered_indices
        result = minimize(
            fun=lambda x: 0.5 * np.dot(residual_fun(x), residual_fun(x)),
            x0=x_0,
            method="SLSQP",
            bounds=list(zip(lower_bounds, upper_bounds)),
            constraints=[{
                "type": "ineq",
                "fun": lambda x: x[higher_index] - x[lower_index],
            }],
            options={"maxiter": 1000, "ftol": 1e-12},
        )
    else:
        result = least_squares(
            fun=residual_fun,
            x0=x_0,
            bounds=(lower_bounds, upper_bounds),
        )
    if not result.success:
        raise RuntimeError(f"Joint nonlinear fit failed: {result.message}")
        
    x_sol = result.x
        
    # predicted signal
    predicted_water, predicted_metab = joint_model.get_signals(
        x_sol,
        acq_param_water,
        acq_param_metab,
    )
    
    # residuals
    predicted_water = np.asarray(predicted_water, dtype=float).ravel()
    target_water = np.asarray(target_water, dtype=float).ravel()
    
    predicted_metab = np.asarray(predicted_metab, dtype=float).ravel()
    target_metab = np.asarray(target_metab, dtype=float).ravel()
    
    if predicted_water.shape != target_water.shape:
        raise ValueError("Water prediction/target lengths differ.")
    if predicted_metab.shape != target_metab.shape:
        raise ValueError("Metabolite prediction/target lengths differ.")
    
    residual_water = (predicted_water - target_water) / sigma_water
    residual_metab = (predicted_metab - target_metab) / sigma_metab
  

    return [x_sol, x_0, residual_water, residual_metab]



def nls_joint_parallel(
        signal_water,signal_metab,
        microstruct_joint_model,
        acq_param_water,
        acq_param_metab,
        param_lim,
        initial_gt_joint,
        N,
        max_nls_verif,
        n_cores,
        sigma_water=1.0,
        sigma_metab=1.0,
        water_weight=1.0,
        metabolite_weight=1.0,
        normalize_by_n=True,
       ):
    
    """
    Parallelized version of the non-linear least squares algorithm.

    :param signal: signal for all b-values (shells) and diffusion times (Deltas)
    :param N: number of ground truth to estimate
    :param microstruct_model: microstructure model to use
    :param acq_param: acquisition parameters
    :param nls_param_lim: bounds for the estimation in the non-linear least squares algorithm
    :param max_nls_verif: maximum number of times the non-linear least squares algorithm is run for each ground truth
    :param initial_gt: the initial ground truth to start the optimization from. If None, random initializations are used.
    :param n_cores: number of cores to use for the parallelization. If -1, all available cores are used.
    :return: x_sol: estimated ground truth
    :return: x_0: initial ground truth
    """
    x_0 = np.empty([N, microstruct_joint_model.n_params])
    x_sol = np.empty([N, microstruct_joint_model.n_params])
    residuals_water = np.empty_like(signal_water)
    residual_metab  = np.empty_like(signal_metab)

    if initial_gt_joint is None:
        initial_gt_joint = [None for _ in range(N)]
    logging.info('Running Parallelized Non-linear Least Squares')
 

    x_parallel = Parallel(n_jobs=n_cores)(
        delayed(nls_loop_verified)(microstruct_joint_model=microstruct_joint_model, 
                                   target_water=signal_water[irunning],target_metab=signal_metab[irunning],
                                   acq_param_water=acq_param_water, acq_param_metab=acq_param_metab, 
                                   initial_gt_joint=initial_gt_joint[irunning],
                                   param_lim=param_lim, 
                                   sigma_water=sigma_water, sigma_metab=sigma_metab, water_weight=water_weight, metabolite_weight=metabolite_weight,
                                   normalize_by_n = normalize_by_n,
                                   max_nls_verif=max_nls_verif,
                                   )
        for irunning in tqdm(range(N))
    )  # n_jobs=-1, verbose=50 for verbose
    # NLS_loop_verified is NLS_loop run several times until NLS doesn't output any boundary. Defined below.
    verif_failed_count = 0
    for index in range(N):
        x_sol[index] = x_parallel[index][0]
        x_0[index] = x_parallel[index][1]
        verif_failed_count += x_parallel[index][2]
        residuals_water[index] = x_parallel[index][3]
        residual_metab[index] = x_parallel[index][4]
    logging.info(f"Failed {max_nls_verif}-times border verification procedure : {verif_failed_count} out of {N}")
    logging.info('Non-linear Least Squares completed')
    
    return x_sol, x_0, residuals_water, residual_metab


####################################################################
# Verification of each NLS loop max_nls_verif times
####################################################################


# def touch_border(x_sol, nls_param_lim, n_param):
#     """
#     Check if the NLS algorithm has touched the border of the parameter space.
#     :param x_sol: estimated ground truth
#     :param nls_param_lim: bounds for the estimation in the non-linear least squares algorithm
#     :param n_param: number of parameters
#     :return: True if the NLS algorithm has touched the border of the parameter space, False otherwise
#     """
#     for ind_p in range(n_param):
#         if nls_param_lim[ind_p][0] != nls_param_lim[ind_p][1]:
#             if x_sol[ind_p] == nls_param_lim[ind_p][0] or x_sol[ind_p] == nls_param_lim[ind_p][1]:
#                 return True
#     return False

def touch_border(x_sol, nls_param_lim, n_param, tol=1e-6):
    x = np.asarray(x_sol, dtype=float)[:n_param]
    bounds = np.asarray(nls_param_lim, dtype=float)[:n_param]

    lower = bounds[:, 0]
    upper = bounds[:, 1]
    width = upper - lower

    # Tolerance relative to each parameter's allowed range
    tolerance = tol * width
    active = width > 0

    near_lower = np.abs(x - lower) <= tolerance
    near_upper = np.abs(x - upper) <= tolerance

    return bool(np.any(active & (near_lower | near_upper)))

def nls_loop_verified(microstruct_joint_model, target_water,target_metab, acq_param_water, acq_param_metab, initial_gt_joint,
                       param_lim, sigma_water=1.0, sigma_metab=1.0, water_weight=1.0, metabolite_weight=1.0,
                       normalize_by_n = True,
                       max_nls_verif=5,
                    ):
    """
    Verification of each NLS loop max_nls_verif times.
    :param target_signal: signal for all b-values (shells) and diffusion times (Deltas)
    :param microstruct_model: microstructure model
    :param acq_param: acquisition parameters
    :param nls_param_lim: bounds for the estimation in the non-linear least squares algorithm
    :param initial_gt: the initial ground truth to start the optimization from. If None, random initializations are used.
    :param max_nls_verif: maximum number of times the non-linear least squares algorithm is run for each ground truth
    :return: x_sol: estimated ground truth
    :return: x_0: initial ground truth
    :return: verif_failed: array of booleans indicating if the NLS algorithm has touched the border of the parameter space
    """
    
    bounds = np.asarray(param_lim, dtype=float)
    if bounds.shape != (microstruct_joint_model.n_params, 2):
        raise ValueError(
            f"Expected parameter limits with shape "
            f"({microstruct_joint_model.n_params}, 2); got {bounds.shape}."
        )
    ordered_indices = getattr(
        microstruct_joint_model,
        "ordered_diffusivity_indices",
        None,
    )
    first_start = _initial_point(initial_gt_joint, bounds, ordered_indices)

    best_result = None
    best_score = np.inf
    original_start = first_start.copy()
    attempts = max(1, max_nls_verif)

    for attempt in range(attempts):
        if attempt == 0:
            start = first_start
        else:
            start = _initial_point(None, bounds, ordered_indices)

        current = nls_loop(
            microstruct_joint_model,
            target_water,
            target_metab,
            acq_param_water,
            acq_param_metab,
            start,
            param_lim,
            sigma_water=sigma_water,
            sigma_metab=sigma_metab,
            water_weight=water_weight,
            metabolite_weight=metabolite_weight,
            normalize_by_n=normalize_by_n,
        )
        x_sol = current[0]
        objective_residuals = microstruct_joint_model.get_residuals(
            x_sol,
            target_water,
            target_metab,
            acq_param_water,
            acq_param_metab,
            sigma_water,
            sigma_metab,
            water_weight,
            metabolite_weight,
            normalize_by_n,
        )
        score = float(np.dot(objective_residuals, objective_residuals))
        if score < best_score:
            best_score = score
            best_result = current

        if not touch_border(x_sol, param_lim, microstruct_joint_model.n_params):
            break

    x_sol, _, res_water, res_metab = best_result
    verif_failed = int(
        touch_border(x_sol, param_lim, microstruct_joint_model.n_params)
    )
    return [x_sol, original_start, verif_failed, res_water, res_metab]
