"""
Compose the filament orientation error budget of the second-moment estimator (method "s") from its components, via the
spherical law of cosines:
    B0: no errors (needs no file)
    B1: host galaxy localization and BORG SDSS posterior (measured; pooled over jet systems, realizations and draws)
        + voxelization (simulated)
    B2: B1 + an assumed error for the systematics of the BORG SDSS data model (gravity model, galaxy bias model,
        redshift-space distortions), Fisher distributed with median 'FILAMENT_ERROR_UNMODELLED_MEDIAN'; a stopgap until
        these are measured, which shows how sensitive kappa_j is to them

Composition assumes that the direction of each component is isotropic about the axis it perturbs. Under that assumption,
the distribution of the total error does not depend on the order in which the components are composed.
"""
# Imports: third-party
import numpy as np
# Imports: first-party
from jets.config import FILAMENT_ERROR_UNMODELLED_MEDIAN, FILAMENT_NUMBER_OF_SIMULATIONS, SEED
from jets.paths import DIR_OUTPUT
from jets.sphere_utils import composeAngularErrors, polynomialLegendreMeanSample, sampleAnglesFisher

# Initialize settings.
labelsSample    = ("Mpc", "kpc")
labelMethod     = "s"      # filament orientation estimator
numberOfSamples = int(1e6) # in 1; per budget

# Load the voxelization errors, which do not depend on the sample.
errorsVoxelization = np.radians(np.load(DIR_OUTPUT / f"filament_orientation_errors_voxelization_{FILAMENT_NUMBER_OF_SIMULATIONS}_{labelMethod}.npy")) # in rad

RNG = np.random.default_rng(SEED)
for labelSample in labelsSample:
    # Pool the localization and posterior errors over jet systems, realizations and draws, and compose them with voxelization.
    pathErrorsLocalizationPosterior = DIR_OUTPUT / f"filament_orientation_errors_localization_posterior_{labelSample}_{labelMethod}.npy"
    errorsLocalizationPosterior     = np.radians(np.load(pathErrorsLocalizationPosterior).astype(float).ravel()) # in rad
    errorsTotal       = {}
    errorsTotal["B1"] = composeAngularErrors(RNG.choice(errorsLocalizationPosterior, size = numberOfSamples),
                                             RNG.choice(errorsVoxelization,          size = numberOfSamples), RNG) # in rad

    # Compose B1 with the assumed unmodelled error, drawn with a random number generator of its own, so that B1 does not change.
    RNGUnmodelled     = np.random.default_rng([SEED, *f"{labelSample} B2".encode()])
    errorsTotal["B2"] = composeAngularErrors(errorsTotal["B1"],
                                             sampleAnglesFisher(np.radians(FILAMENT_ERROR_UNMODELLED_MEDIAN), numberOfSamples, RNGUnmodelled),
                                             RNGUnmodelled) # in rad

    for labelBudget, errors in errorsTotal.items():
        errorsDegrees = np.degrees(np.minimum(errors, np.pi - errors)) # in deg; folded into [0, 90], as axes are undirected
        pathErrors    = DIR_OUTPUT / f"filament_orientation_errors_total_{labelBudget}_{labelSample}_{labelMethod}.npy"
        np.save(pathErrors, errorsDegrees)
        print(f"{labelSample}, budget {labelBudget}: {np.median(errorsDegrees):5.2f} deg (median), {np.percentile(errorsDegrees, 10):5.2f} deg "
              f"(10th percentile), {np.percentile(errorsDegrees, 90):5.2f} deg (90th percentile); "
              f"E[P_2] = {polynomialLegendreMeanSample(np.radians(errorsDegrees), 2):.3f}. Saved to '{pathErrors}'.")
