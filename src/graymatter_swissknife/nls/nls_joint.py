"""Joint nonlinear least-squares fitting for NEXI and intracellular SANDI.

Expected joint-model interface
------------------------------
The ``joint_model`` object must provide:

* ``n_params``
* ``param_lim`` with shape ``(n_params, 2)``
* ``constraints`` (optional list of functions applied to initialization)
* ``get_signals(x, acq_param_water, acq_param_metab)``

For ``NexiSandiJoint``, the expected parameter order is::

    [t_ex, Di_water, De_water, f_total,
     Di_metab, rs, fs_conditional]

The two fitted fractions can subsequently be converted to absolute fractions:

    f_soma = f_total * fs_conditional
    f_neurite = f_total * (1 - fs_conditional)
    f_extra = 1 - f_total

This module deliberately remains separate from the existing single-model NLS.
"""

import logging

import numpy as np
import scipy.optimize as op
from joblib import Parallel, delayed
from tqdm import tqdm
from scipy.optimize import least_squares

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
    
    # Check if the initial solution is valid, otherwise generate a new random one
    if not (initial_gt_joint is None):
        x_0 = initial_gt_joint
        
    if np.any(np.isnan(x_0)) | np.any(np.isinf(x_0)):
        print('problem with x0')
        
    # Fit
    result = least_squares(
        fun=joint_model.get_residuals,
        x0=initial_gt_joint,
        bounds=(joint_model.lower_bounds, joint_model.upper_bounds),
        args=(
            target_water,
            target_metab,
            acq_param_water,
            acq_param_metab,
            sigma_water,
            sigma_metab,
            water_weight,
            metabolite_weight,
            normalize_by_n,
        ),
        )
        
    x_sol = result.x
        
    # predicted signal
    predicted_water, predicted_metab = joint_model.get_signals(
        x_sol,
        acq_param_water,
        acq_param_metab,
    )
    
    # residuals
    residual_water = np.asarray(target_water) - np.asarray(predicted_water)
    residual_metab = np.asarray(target_metab) - np.asarray(predicted_metab)
    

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


def touch_border(x_sol, nls_param_lim, n_param):
    """
    Check if the NLS algorithm has touched the border of the parameter space.
    :param x_sol: estimated ground truth
    :param nls_param_lim: bounds for the estimation in the non-linear least squares algorithm
    :param n_param: number of parameters
    :return: True if the NLS algorithm has touched the border of the parameter space, False otherwise
    """
    for ind_p in range(n_param):
        if nls_param_lim[ind_p][0] != nls_param_lim[ind_p][1]:
            if x_sol[ind_p] == nls_param_lim[ind_p][0] or x_sol[ind_p] == nls_param_lim[ind_p][1]:
                return True
    return False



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
    
    nls_loop_return = nls_loop(microstruct_joint_model, target_water,target_metab, acq_param_water, acq_param_metab, initial_gt_joint,
                                 param_lim, sigma_water=sigma_water, sigma_metab=sigma_metab, 
                                 water_weight=water_weight, metabolite_weight=metabolite_weight,
                                 normalize_by_n=normalize_by_n)
    
    x_sol, x_0, res_water, res_metab = nls_loop_return[0], nls_loop_return[1],  nls_loop_return[2], nls_loop_return[3]
    iter_nb = 1
    while touch_border(x_sol, param_lim, microstruct_joint_model.n_params) and iter_nb < max_nls_verif:
        nls_loop_return = nls_loop(microstruct_joint_model, target_water,target_metab, acq_param_water, acq_param_metab, initial_gt_joint,
                                     param_lim, sigma_water=sigma_water, sigma_metab=sigma_metab, 
                                     water_weight=water_weight, metabolite_weight=metabolite_weight,
                                     normalize_by_n=normalize_by_n)
        x_sol, x_0, res_water, res_metab = nls_loop_return[0], nls_loop_return[1],  nls_loop_return[2], nls_loop_return[3]
        iter_nb += 1
    if touch_border(x_sol, param_lim, microstruct_joint_model.n_params) and iter_nb == max_nls_verif:
        verif_failed = 1
        # logging.info("Border touched " + str(int(max_nls_verif)) + " times !")
    else:
        verif_failed = 0
    return [x_sol, x_0, verif_failed, res_water, res_metab]
