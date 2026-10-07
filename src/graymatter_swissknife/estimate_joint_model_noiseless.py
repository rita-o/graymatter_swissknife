import os
import logging
import argparse
import numpy as np
import nibabel as nib
from .powderaverage.powderaverage import powder_average, save_data_as_npz
from .models.find_model import find_model
from .models.parameters.acq_parameters import AcquisitionParameters
from .models.parameters.save_parameters import save_estimations_as_nifti, save_initialization_as_nifti, save_residuals_as_nifti
from .nls.gridsearch import find_nls_initialization
from .nls.nls_joint import nls_joint_parallel
from .models.SANDI.sandi_joint_dwi_dmrs import Sandi_joint_dwi_dmrs
from .models.SANDIX.sandix_joint_dwi_dmrs import Sandix_joint_dwi_dmrs


def prepare_modality(
    dwi_path,
    bvals_path,
    delta_path,
    small_delta,
    model_name,
    mask_path,
    in_path,
    out_path,
    adjust_parameter_limits=None,
    fixed_parameters=None,
    save_nls_initialization=True,
    debug=False,
):
    """Prepare one signal and its model for joint fitting."""

    os.makedirs(out_path, exist_ok=True)

    # Convert into powder average
    powder_average_path, updated_bvals_path, updated_delta_path, updated_mask_path = powder_average(
        dwi_path, bvals_path, delta_path, mask_path, in_path, debug=debug
    )
    # Model without Rician Mean correction
    powder_average_signal_npz_filename = save_data_as_npz(
        powder_average_path, updated_bvals_path, updated_delta_path, updated_mask_path, in_path, debug=debug
    )

    # Load the powder average signal, b-values and diffusion time (acquisition parameters)
    powder_average_signal_npz = np.load(powder_average_signal_npz_filename)
    signal = powder_average_signal_npz['signal']
    voxel_mask = powder_average_signal_npz['mask'].astype(bool)
    voxel_affine = np.asarray(nib.load(updated_mask_path).affine)
    voxel_nb = len(signal)
    bvals = powder_average_signal_npz['b']
    delta = powder_average_signal_npz['delta']
    acq_param = AcquisitionParameters(bvals, delta, small_delta=small_delta)
    
    # Define the parameter limits for the Non-Linear Least Squares
    microstruct_model = find_model(model_name)
    parameter_limits = np.array(microstruct_model.param_lim, dtype=float, copy=True)
    grid_search_nb_points = microstruct_model.grid_search_nb_points
    
    # Replace the NLS parameter limits if adjust_parameter_limits is provided
    if adjust_parameter_limits is not None:
        # Assert that the number of parameters in the model and the number of fixed parameters are the same
        assert (len(adjust_parameter_limits) == microstruct_model.n_params - 1) or (len(adjust_parameter_limits) == microstruct_model.n_params), "The number of parameters in the model and the length of adjust_parameter_limits are different. Set the unchanged parameter limits in the adjust_parameter_limits tuple to None."

        # Replace the NLS parameter limits for the fixed parameters
        for i, (adjust_parameter_limit) in enumerate(adjust_parameter_limits):
            if adjust_parameter_limit is not None:
                assert len(adjust_parameter_limit) == 2, "The adjusted parameter limits must be a tuple of two values."
                parameter_limits[i] = [adjust_parameter_limit[0], adjust_parameter_limit[1]]
    
    # Replace the NLS parameter limits for the fixed parameters if provided
    if fixed_parameters is not None:
        # Assert that the number of parameters in the model and the number of fixed parameters are the same
        assert microstruct_model.n_params == len(fixed_parameters), "The number of parameters in the model and the length of fixed_parameters are different. Set the moving parameters in the fixed_parameters tuple to None."

        # Replace the NLS parameter limits for the fixed parameters
        for i, fixed_param in enumerate(fixed_parameters):
            if fixed_param is not None:
                epsilon = max(1e-10, abs(fixed_param) * 1e-10)
                parameter_limits[i] = [fixed_param - epsilon, fixed_param + epsilon]
    
    microstruct_model.param_lim = parameter_limits

    # Compute the initial Ground Truth to start the NLS with if requested
    initial_grid_search = True
    initial_gt = None
    if initial_grid_search:
        initial_gt = find_nls_initialization(
            signal, None, voxel_nb, acq_param, microstruct_model, parameter_limits, grid_search_nb_points, debug=debug
        )
        # Print how many problems were found in the initialization
        if debug:
            problematic_init_mask = np.any(np.isinf(initial_gt), axis=1) | np.any(np.isnan(initial_gt), axis=1)
            number_of_problems = np.sum(problematic_init_mask)
            if number_of_problems > 0:
                logging.info(f"Problems found in the initialization: {np.sum(np.isnan(initial_gt))} out of {voxel_nb} voxels.")
                logging.info(f"Some of the problems are: {initial_gt[problematic_init_mask]}")
        
        # Save the initialization as nifti
        if save_nls_initialization:
            save_initialization_as_nifti(initial_gt, microstruct_model, powder_average_path, updated_mask_path, out_path)


    return {
        "signal": signal,
        "voxel_nb": len(signal),
        "voxel_mask": voxel_mask,
        "voxel_affine": voxel_affine,
        "model": microstruct_model,
        "acq_param": acq_param,
        "powder_average_path": powder_average_path,
        "updated_mask_path": updated_mask_path,
        "param_lim": parameter_limits,
        "initial_gt": initial_gt,

    }


def estimate_joint_model_noiseless(model_name, dwi_path, bvals_path, delta_path, small_delta,  
                                   model_name_dmrs, dmrs_path,  bvals_dmrs_path, delta_dmrs_path, small_dmrs_delta,
                                   out_path,
                                   mask_path=None, 
                                   fixed_parameters_water=None, adjust_parameter_limits_water=None, 
                                   fixed_parameters_metab=None, adjust_parameter_limits_metab=None, 
                                   save_nls_initialization=True,
                                   optimization_method='NLS', n_cores=-1, force_cpu=False, debug=False, 
                                   shared_parameters="radius",
                                   ):
    """
    Estimate the noiseless NEXI model parameters for a given set of preprocessed signals,
    providing the b-values and diffusion times. A mask is optional but highly recommended.

    Parameters
    ----------
    dwi_path : str
        Path to the preprocessed DWI signal.
    bvals_path : str
        Path to the b-values file. b-values must be provided in ms/µm².
    delta_path : str
        Path to the big delta file. Δ must be provided in ms.
    small_delta : float
        Small delta value in ms.
    out_path : str
        Path to the output directory. If the directory does not exist, it will be created.
    mask_path : str, optional
        Path to the mask file. The default is None.
    shared_parameters : str, optional
        Joint parameters to share between water and metabolite models:
        ``"radius"``, ``"fs"``, or ``"both"``. Defaults to ``"radius"``.
    fixed_parameters : tuple, optional
        Allows to fix some parameters of the model if not set to None. Tuple of fixed parameters for the model. 
        The tuple must have the same length as the number of parameters of the model.
        Example of use: Fix Di to 2.0µm²/ms and De to 1.0µm²/ms in the NEXI model by specifying fixed_parameters=(None, 2.0 , 1.0, None)
    adjust_parameter_limits : tuple, optional
        Allows to adjust the parameter limits for the Non-Linear Least Squares if not set to None. Tuple of adjusted parameter limits for the model.
        The tuple must have the same length as the number of parameters of the model.
        Example of use: Adjust the parameter limits for Di to [1.5, 2.5]µm²/ms and De to [0.5, 1.5]µm²/ms in the NEXI model by specifying adjust_parameter_limits=(None, [1.5, 2.5], [0.5, 1.5], None)
    optimization_method : string, optional
        Optimization method to use. 'NLS' for Non-Linear Least Squares. 'XGBoost' for XGBoost (Machine Learning). 
        The default is 'NLS'.
    xgboost_model_path : string, optional
        Path to your future or pretrained XGBoost model file. Allowed file extensions are json or ubj.
        Example: 'yourfolder/cohort_microstructuremodel.ubj'. 
        The default is None.
    retrain_xgboost : bool, optional
        If True, the XGBoost model will be retrained. If False, the XGBoost model will be loaded from the xgboost_model_path.
    n_cores : int, optional
        Number of cores to use for the parallelization. If -1, all available cores are used. The default is -1.
    debug : bool, optional
        Debug mode. The default is False.

    Returns
    -------
    None.
    """
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')  # Set the logging level to INFO or desired level

    # Create the output directory if it does not exist
    if not os.path.exists(out_path):
        os.makedirs(out_path)
   
    # Check the optimization method
    optimization_method = optimization_method.lower()
    assert optimization_method in ['nls'], "The optimization method must be 'NLS'."


    output_root = out_path

    water_input_path  = os.path.join(output_root, "water_inputs")
    metab_intput_path = os.path.join(output_root, "metab_inputs")
    water_output_path = os.path.join(output_root, "water_outputs")
    metab_output_path = os.path.join(output_root, "metab_outputs")
    
    os.makedirs(water_output_path, exist_ok=True)
    os.makedirs(metab_output_path, exist_ok=True)

    water = prepare_modality(
        dwi_path=dwi_path,
        bvals_path=bvals_path,
        delta_path=delta_path,
        small_delta=small_delta,
        model_name=model_name,
        mask_path=mask_path,
        in_path=water_input_path,
        out_path=water_output_path,
        adjust_parameter_limits=adjust_parameter_limits_water,
        fixed_parameters=fixed_parameters_water,
        save_nls_initialization=save_nls_initialization,
        debug=debug,
    )
    
    metab = prepare_modality(
        dwi_path=dmrs_path,
        bvals_path=bvals_dmrs_path,
        delta_path=delta_dmrs_path,
        small_delta=small_dmrs_delta,
        model_name=model_name_dmrs,
        mask_path=mask_path,  
        in_path=metab_intput_path,
        out_path=metab_output_path,
        adjust_parameter_limits=adjust_parameter_limits_metab,
        fixed_parameters=fixed_parameters_metab,
        save_nls_initialization=save_nls_initialization,
        debug=debug,
    )

    if water["voxel_nb"] != metab["voxel_nb"]:
        raise ValueError(
            "Water and metabolite signals must contain the same number of "
            "spatially corresponding voxels for voxel-wise joint fitting. "
            f"Got {water['voxel_nb']} water voxels and "
            f"{metab['voxel_nb']} metabolite voxels."
        )

    if (
        not np.array_equal(water["voxel_mask"], metab["voxel_mask"])
        or not np.allclose(water["voxel_affine"], metab["voxel_affine"])
    ):
        raise ValueError(
            "Water and metabolite signals must use the same voxel mask, "
            "voxel ordering, and spatial affine for voxel-wise joint fitting."
        )

    voxel_nb = water["voxel_nb"]

    # Combine model
    if water["model"].name=='SANDI':
        joint_model = Sandi_joint_dwi_dmrs(
            water_model=water["model"],
            metabolite_model=metab["model"],
            shared_parameters=shared_parameters,
        )
        print('Doing a Sandi water combined with Sandi intracellular metab model')
    elif water["model"].name=='SANDIX':
        joint_model = Sandix_joint_dwi_dmrs(
            water_model=water["model"],
            metabolite_model=metab["model"],
            shared_parameters=shared_parameters,
        )
        print('Doing a Sandix water combined with Sandi intracellular metab model')

        
    # Combine initial GT
    initial_gt_water = water["initial_gt"]
    initial_gt_metab = metab["initial_gt"]
    initial_gt_joint = np.empty(
        (voxel_nb, joint_model.n_params),
        dtype=float,
    )
    for voxel_idx in range(voxel_nb):
        initial_gt_joint[voxel_idx] = joint_model.merge_parameters(
            params_water=initial_gt_water[voxel_idx],
            params_metab=initial_gt_metab[voxel_idx],
        )
    initial_gt_joint = np.clip(
        initial_gt_joint,
        joint_model.lower_bounds,
        joint_model.upper_bounds,
    )
    
    # Check the optimization method
    optimization_method = optimization_method.lower()
    assert optimization_method in ['nls'], "The optimization method must be 'NLS'."
    
    # Run joint fitting
    x_sol, _, residuals_water, residual_metab = nls_joint_parallel(
        signal_water=water["signal"],
        signal_metab=metab["signal"],
        microstruct_joint_model=joint_model,
        acq_param_water=water["acq_param"],
        acq_param_metab=metab["acq_param"],
        param_lim=joint_model.param_lim,
        initial_gt_joint=initial_gt_joint,
        N=voxel_nb,
        max_nls_verif=5,
        n_cores=n_cores,
        sigma_water=10.0,
        sigma_metab=1.0,
        water_weight=1.0,
        metabolite_weight=1.0,
        normalize_by_n=True,
    )
    
    
    estimates_water = np.full((voxel_nb, water["model"].n_params), np.nan)
    estimates_metab = np.full((voxel_nb, metab["model"].n_params),  np.nan)

    for voxel_idx in range(voxel_nb):
        estimates_water[voxel_idx], estimates_metab[voxel_idx] = joint_model.split_parameters(x_sol[voxel_idx])
    
    modalities = [
        {
            "name": "water",
            "model": water["model"],
            "estimations": estimates_water,
            "initial_gt": initial_gt_water,
            "residuals": residuals_water,
            "powder_average_path": water["powder_average_path"],
            "updated_mask_path": water["updated_mask_path"],
            "output_path": water_output_path,
        },
        {
            "name": "metabolite",
            "model": metab["model"],
            "estimations": estimates_metab,
            "initial_gt": initial_gt_metab,
            "residuals": residual_metab,
            "powder_average_path": metab["powder_average_path"],
            "updated_mask_path": metab["updated_mask_path"],
            "output_path": metab_output_path,

        },
    ]
    
    for modality in modalities:
            modality_name       = modality["name"]
            microstruct_model   = modality["model"]
            estimations         = modality["estimations"]
            residuals           = modality["residuals"]
            powder_average_path = modality["powder_average_path"]
            updated_mask_path   = modality["updated_mask_path"]
            initial_gt          = modality["initial_gt"]
            out_path            = modality["output_path"]

        
            np.savez_compressed(
                os.path.join(out_path,f"{modality_name}_{microstruct_model.name.lower()}_estimations.npz"),
                estimations=estimations,
                estimation_init=initial_gt,
            )
    
            # Save the NEXI model parameters as nifti
            save_estimations_as_nifti(estimations, microstruct_model, powder_average_path, updated_mask_path, out_path, optimization_method)
            
            # Save residuals
            save_residuals_as_nifti(residuals, powder_average_path, updated_mask_path, out_path, filename="mean_residuals")
            
            # Save the initialization as nifti
            if save_nls_initialization:
                save_initialization_as_nifti(initial_gt, microstruct_model, powder_average_path, updated_mask_path, out_path)
                
          
if __name__ == '__main__':
    # Parse arguments
    parser = argparse.ArgumentParser(
        description='Estimate the NEXI model parameters for a given set of preprocessed '
        'signals, providing the b-values and diffusion time.'
    )
    parser.add_argument('model_name', help='microstructure model name between Nexi, Smex, Sandi, Sandix and Gem. NexiDot is also possible.')
    parser.add_argument('dwi_path', help='path to the preprocessed signals')
    # For conversion from b-values in s/µm² to b-values in ms/µm², divide by 1000
    parser.add_argument('bvals_path', help='path to the b-values (in ms/µm²) txt file')
    parser.add_argument('delta_path', help='path to the diffusion times (in ms) txt file')
    parser.add_argument('out_path', help='path to the output folder')
    # potential arguments
    # Set to None if not provided
    parser.add_argument('--small_delta', help='small delta (in ms)', required=False, type=float, default=None)
    parser.add_argument('--mask_path', help='path to the mask', required=False, default=None)
    parser.add_argument('--fixed_parameters', help='tuple of fixed parameters', required=False, default=None)
    parser.add_argument('--adjust_parameter_limits', help='tuple of adjusted parameter limits', required=False, default=None)
    parser.add_argument('--save_nls_initialization', help='boolean to save the Non-Linear Least Square initialization', required=False, default=False)
    parser.add_argument('--optimization_method', help='optimization method to use', required=False, default='NLS')
    parser.add_argument('--xgboost_model_path', help='path to the XGBoost model file', required=False, default=None)
    parser.add_argument('--retrain_xgboost', help='retrain the XGBoost model', required=False, action='store_true')
    parser.add_argument('--n_cores', help='number of cores to use for the parallelization', required=False, type=int, default=-1)
    parser.add_argument('--force_cpu', help='debug mode - GPU low memory', required=False, action='store_true')
    parser.add_argument('--debug', help='debug mode', required=False, action='store_true')
    args = parser.parse_args()

    # estimate_nexi(**vars(parser.parse_args()))
    estimate_joint_model_noiseless(model_name=args.model_name, dwi_path=args.dwi_path, bvals_path=args.bvals_path, delta_path=args.delta_path, 
                             small_delta=args.small_delta, out_path=args.out_path, mask_path=args.mask_path, 
                             fixed_parameters=args.fixed_parameters, adjust_parameter_limits=args.adjust_parameter_limits, 
                             save_nls_initialization=args.save_nls_initialization,
                             optimization_method=args.optimization_method, 
                             xgboost_model_path=args.xgboost_model_path, retrain_xgboost=args.retrain_xgboost,
                             n_cores=args.n_cores, force_cpu=args.force_cpu, debug=args.debug)
