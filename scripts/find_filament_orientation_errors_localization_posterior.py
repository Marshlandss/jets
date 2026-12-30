"""
Measure the filament orientation error from host galaxy localization and the BORG SDSS posterior taken together, for the
second-moment estimator (method "s").

For each jet system, the 'measured filament axis' is the one found in the BORG SDSS posterior mean density cube at the
host's redshift-space position ('best_angle_s'). The plausible true axes are those found in the posterior realizations
at the host positions drawn from its line-of-sight peculiar velocity distribution
('find_filament_orientations_borg_sdss_realizations.py'). This script saves the angles between the latter and the former,
for every realization and draw: the error distribution that the inference of the jet Watson concentration kappa_j
marginalizes over. The reference axis is the one that the APADs use, rather than the realizations' own principal axis,
because the quantity of interest is how far the true axis may be from the axis used in the APADs.
"""
# Imports: third-party
import numpy as np
# Imports: first-party
from jets.filament_orientation import loadFilamentAxes
from jets.paths import DIR_OUTPUT
from jets.sphere_utils import axialSeparationCartesian

# Initialize settings.
labelsSample = ("Mpc", "kpc")
labelMethod  = "s" # filament orientation estimator

for labelSample in labelsSample:
    # Load the mean cube axes, of shape (numberOfJetSystems, 3), and the realization draw axes, of shape
    # (numberOfJetSystems, numberOfRealizations, numberOfDraws, 3), both in the order of the mean cube catalogue.
    axesMean  = loadFilamentAxes(DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_mean.xlsx", labelMethod)
    axesDraws = np.load(DIR_OUTPUT / f"filament_axes_draws_{labelSample}_realizations_{labelMethod}.npy").astype(float)
    if axesDraws.shape[0] != axesMean.shape[0]:
        raise ValueError(f"{labelSample}: the realization draws list {axesDraws.shape[0]} jet systems, the mean cube catalogue {axesMean.shape[0]}.")

    # Calculate the angles between the draw axes and the mean cube axes; shape (numberOfJetSystems, numberOfRealizations, numberOfDraws).
    errorsAngular = axialSeparationCartesian(axesDraws, axesMean[ : , None, None, : ]) # in deg
    pathErrors    = DIR_OUTPUT / f"filament_orientation_errors_localization_posterior_{labelSample}_{labelMethod}.npy"
    np.save(pathErrors, errorsAngular.astype(np.float32))
    print(f"{labelSample}: {errorsAngular.shape[0]} jet systems x {errorsAngular.shape[1]} realizations x {errorsAngular.shape[2]} draws; "
          f"error {np.median(errorsAngular):.2f} deg (median), {np.percentile(errorsAngular, 16):.2f} to {np.percentile(errorsAngular, 84):.2f} deg "
          f"(16th to 84th percentile). Saved to '{pathErrors}'.")
