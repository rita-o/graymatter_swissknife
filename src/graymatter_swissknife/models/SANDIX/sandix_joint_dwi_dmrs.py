import numpy as np


class Sandix_joint_dwi_dmrs:
    """
    Joint fit of water SANDI and intracellular metabolite SANDI.

    >> Joint parameters:
            [tex,
            Di_water,
            De_water,
            f_total,
            rs,  # shared parameter
            fs_relative_water,
            Di_metab,
            fs_relative_metab,
            ]


    >> Water parameters:
            [tex,
            Di_water,
            De_water,
            f_total,
            rs,
            fs_relative_water,
            ]


    >> Metabolite parameters
        [Di_metab,
        rs,  # shared with water
        fs_relative_metab,
        ]
    """

    def __init__(
            self,
            water_model,
            metabolite_model,
            param_lim_water=None,
            param_lim_metab=None,
            ):
        self.water_model = water_model
        self.metabolite_model = metabolite_model

        self.n_params = 8
        self.ordered_diffusivity_indices = (1, 2)

        self.param_names = [
            "t_ex",
            "Di_water",
            "De_water",
            "f_total",
            "rs",
            "fs_relative_water",
            "Di_metab",
            "fs_relative_metab",
        ]

        self.param_names_water = [
            "t_ex",
            "Di_water",
            "De_water",
            "f_total",
            "rs",
            "fs_relative_water",
        ]

        self.param_names_metab = [
            "Di_metab",
            "rs",
            "fs_relative_metab",
        ]

       
        if param_lim_water is None:
            param_lim_water = water_model.param_lim

        if param_lim_metab is None:
            param_lim_metab = metabolite_model.param_lim

        self.param_lim_water = np.array(
            param_lim_water,
            dtype=float,
            copy=True,
        )
        
        self.param_lim_metab = np.array(
            param_lim_metab,
            dtype=float,
            copy=True,
        )

        # Build the joint parameter limits
        self.param_lim = self.merge_parameter_limits(
            self.param_lim_water,
            self.param_lim_metab,
        )

        # Convenient format for scipy.optimize.least_squares
        self.lower_bounds = self.param_lim[:, 0]
        self.upper_bounds = self.param_lim[:, 1]
     
    def set_parameter_limits(self, parameter_limits):
        parameter_limits = np.asarray(parameter_limits, dtype=float)
    
        if parameter_limits.shape != (self.n_params, 2):
            raise ValueError(
                f"Expected parameter limits with shape "
                f"({self.n_params}, 2)."
            )
    
        self.param_lim = parameter_limits.copy()
        self.lower_bounds = self.param_lim[:, 0].copy()
        self.upper_bounds = self.param_lim[:, 1].copy()
    
    @staticmethod
    def merge_parameter_limits(
        param_lim_water,
        param_lim_metab,
    ):
        rs_lower = max(
            param_lim_water[4, 0],
            param_lim_metab[1, 0],
        )
        rs_upper = min(
            param_lim_water[4, 1],
            param_lim_metab[1, 1],
        )
        if rs_lower >= rs_upper:
            raise ValueError("Water and metabolite rs limits do not overlap.")

        return np.array([
            param_lim_water[0],
            param_lim_water[1],
            param_lim_water[2],
            param_lim_water[3],
            [rs_lower, rs_upper],
            param_lim_water[5],
            param_lim_metab[0],
            param_lim_metab[2],
        ], dtype=float)

    def split_parameters(self, x):
        """Convert the joint vector into model-specific vectors."""

        (   t_ex,
            Di_water,
            De_water,
            f_total,
            rs,
            fs_relative_water,
            Di_metab,
            fs_relative_metab,
        ) = x

        params_water = np.array([
            t_ex,
            Di_water,
            De_water,
            f_total,
            rs,
            fs_relative_water,
        ])

        params_metab = np.array([
            Di_metab,
            rs,
            fs_relative_metab,
        ])

        return params_water, params_metab

    def merge_parameters(
        self,
        params_water,
        params_metab,
    ):
        """
        Merge model-specific vectors into the joint parameter vector.

        Expected ordering:
            params_water = [
                Di_water, De_water, f_total,
                rs, fs_relative_water
            ]

            params_metab = [
                Di_metab, rs, fs_relative_metab
            ]
        """

        return np.array([
            params_water[0],  # tex_water
            params_water[1],  # Di_water
            params_water[2],  # De_water
            params_water[3],  # f_total
            np.clip(
                0.5 * (params_water[4] + params_metab[1]),
                self.lower_bounds[4],
                self.upper_bounds[4],
            ),
            params_water[5],  # fs_relative_water
            params_metab[0],  # Di_metab
            params_metab[2],  # fs_relative_metab
        ])

    def get_signals(
        self,
        x,
        acq_param_water,
        acq_param_metab,
    ):
        params_water, params_metab = self.split_parameters(x)

        predicted_water = self.water_model.get_signal(
            params_water,
            acq_param_water,
        )

        predicted_metab = self.metabolite_model.get_signal(
            params_metab,
            acq_param_metab,
        )

        return predicted_water, predicted_metab
    
    
    def get_residuals(
        self,
        x,
        target_water,
        target_metab,
        acq_param_water,
        acq_param_metab,
        sigma_water=1.0,
        sigma_metab=1.0,
        water_weight=1.0,
        metabolite_weight=1.0,
        normalize_by_n=True,
        ):
        
        predicted_water, predicted_metab = self.get_signals(
            x,
            acq_param_water,
            acq_param_metab,
        )
    
        residuals_water = (
            np.asarray(predicted_water) - np.asarray(target_water)
        ) / np.asarray(sigma_water)
    
        residuals_metab = (
            np.asarray(predicted_metab) - np.asarray(target_metab)
        ) / np.asarray(sigma_metab)
    
        if normalize_by_n:
            residuals_water /= np.sqrt(residuals_water.size)
            residuals_metab /= np.sqrt(residuals_metab.size)
    
        residuals_water *= np.sqrt(water_weight)
        residuals_metab *= np.sqrt(metabolite_weight)
    
        return np.concatenate([
            residuals_water.ravel(),
            residuals_metab.ravel(),
        ])