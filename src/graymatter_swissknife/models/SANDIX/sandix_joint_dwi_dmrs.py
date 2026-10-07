import numpy as np


class Sandix_joint_dwi_dmrs:
    """Joint water-SANDIX/metabolite-SANDI fit.

    ``shared_parameters`` may be ``"radius"``, ``"fs"``, or ``"both"``.
    """

    def __init__(
            self,
            water_model,
            metabolite_model,
            param_lim_water=None,
            param_lim_metab=None,
            shared_parameters="radius",
            ):
        self.water_model = water_model
        self.metabolite_model = metabolite_model
        self.ordered_diffusivity_indices = (1, 2)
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

        self.shared_parameters = self._parse_shared_parameters(
            shared_parameters
        )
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
        self._build_parameterization()

    @staticmethod
    def _parse_shared_parameters(shared_parameters):
        options = {
            "radius": frozenset(("rs",)),
            "fs": frozenset(("fs_relative",)),
            "both": frozenset(("rs", "fs_relative")),
            "rs": frozenset(("rs",)),
            "fs_relative": frozenset(("fs_relative",)),
        }
        if not isinstance(shared_parameters, str):
            raise ValueError(
                "shared_parameters must be 'radius', 'fs', or 'both'."
            )
        try:
            return options[shared_parameters.lower()]
        except KeyError as exc:
            raise ValueError(
                "shared_parameters must be 'radius', 'fs', or 'both'."
            ) from exc

    @staticmethod
    def _parameter_key(name):
        if name.startswith("rs"):
            return "rs"
        if name.startswith("fs"):
            return "fs_relative"
        return None

    def _build_parameterization(self):
        if self.param_lim_water.shape != (6, 2):
            raise ValueError("Water parameter limits must have shape (6, 2).")
        if self.param_lim_metab.shape != (3, 2):
            raise ValueError("Metabolite parameter limits must have shape (3, 2).")

        self.param_names = []
        self.water_parameter_indices = []
        self.metab_parameter_indices = []
        joint_limits = []
        shared_indices = {}

        for index, name in enumerate(self.param_names_water):
            key = self._parameter_key(name)
            if key in self.shared_parameters:
                joint_name = key
                shared_indices[key] = len(self.param_names)
            elif key is not None:
                joint_name = f"{key}_water"
            else:
                joint_name = name
            self.water_parameter_indices.append(len(self.param_names))
            self.param_names.append(joint_name)
            joint_limits.append(self.param_lim_water[index].copy())

        for index, name in enumerate(self.param_names_metab):
            key = self._parameter_key(name)
            if key in self.shared_parameters:
                joint_index = shared_indices[key]
                joint_limits[joint_index] = np.array([
                    max(joint_limits[joint_index][0], self.param_lim_metab[index, 0]),
                    min(joint_limits[joint_index][1], self.param_lim_metab[index, 1]),
                ])
                if joint_limits[joint_index][0] >= joint_limits[joint_index][1]:
                    raise ValueError(
                        f"Water and metabolite {name} limits do not overlap."
                    )
            else:
                joint_index = len(self.param_names)
                if key is not None:
                    name = f"{key}_metab"
                self.param_names.append(name)
                joint_limits.append(self.param_lim_metab[index].copy())
            self.metab_parameter_indices.append(joint_index)

        self.n_params = len(self.param_names)
        self.param_lim = np.asarray(joint_limits, dtype=float)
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
    
    def split_parameters(self, x):
        """Convert joint parameters into water and metabolite vectors."""
        x = np.asarray(x)
        return (
            x[self.water_parameter_indices].copy(),
            x[self.metab_parameter_indices].copy(),
        )

    def merge_parameters(
        self,
        params_water,
        params_metab,
    ):
        """Combine modality vectors, averaging shared values within bounds."""
        params = np.empty(self.n_params, dtype=float)
        water_indices = set(self.water_parameter_indices)
        for index, joint_index in enumerate(self.water_parameter_indices):
            params[joint_index] = params_water[index]
        for index, joint_index in enumerate(self.metab_parameter_indices):
            if joint_index in water_indices:
                params[joint_index] = 0.5 * (
                    params[joint_index] + params_metab[index]
                )
            else:
                params[joint_index] = params_metab[index]
        return np.clip(params, self.lower_bounds, self.upper_bounds)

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