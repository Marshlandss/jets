"""
Compose the filament orientation error budget of the second-moment estimator (method "s") from its components, via the
spherical law of cosines:
    B0: no errors (needs no file)
    B1: host galaxy localization and BORG SDSS posterior (measured; pooled over jet systems, realizations and draws)
        + voxelization (simulated)
Systematics of the BORG SDSS data model (gravity model, galaxy bias model) are not included yet.

Composition assumes that the direction of each component is isotropic about the axis it perturbs. Under that assumption,
the distribution of the total error does not depend on the order in which the components are composed.
"""
# Imports: third-party
import numpy as np
# Imports: first-party
from jets.config import FILAMENT_NUMBER_OF_SIMULATIONS, SEED
from jets.paths import DIR_OUTPUT
from jets.sphere_utils import composeAngularErrors, polynomialLegendreMeanSample

# Initialize settings.
labelsSample    = ("Mpc", "kpc")
labelMethod     = "s"      # filament orientation estimator
labelBudget     = "B1"
numberOfSamples = int(1e6) # in 1; per budget

# Load the voxelization errors, which do not depend on the sample.
errorsVoxelization = np.radians(np.load(DIR_OUTPUT / f"filament_orientation_errors_voxelization_{FILAMENT_NUMBER_OF_SIMULATIONS}_{labelMethod}.npy")) # in rad

RNG = np.random.default_rng(SEED)
for labelSample in labelsSample:
    # Pool the localization and posterior errors over jet systems, realizations and draws, and compose them with voxelization.
    pathErrorsLocalizationPosterior = DIR_OUTPUT / f"filament_orientation_errors_localization_posterior_{labelSample}_{labelMethod}.npy"
    errorsLocalizationPosterior     = np.radians(np.load(pathErrorsLocalizationPosterior).astype(float).ravel())                 # in rad
    errorsTotal                     = composeAngularErrors(RNG.choice(errorsLocalizationPosterior, size = numberOfSamples),
                                                           RNG.choice(errorsVoxelization,          size = numberOfSamples), RNG) # in rad
    errorsTotalDegrees              = np.degrees(np.minimum(errorsTotal, np.pi - errorsTotal))                                   # in deg; folded into [0, 90], as axes are undirected

    pathErrors = DIR_OUTPUT / f"filament_orientation_errors_total_{labelBudget}_{labelSample}_{labelMethod}.npy"
    np.save(pathErrors, errorsTotalDegrees)
    print(f"{labelSample}, budget {labelBudget}: {np.median(errorsTotalDegrees):5.2f} deg (median), {np.percentile(errorsTotalDegrees, 10):5.2f} deg "
          f"(10th percentile), {np.percentile(errorsTotalDegrees, 90):5.2f} deg (90th percentile); "
          f"E[P_2] = {polynomialLegendreMeanSample(np.radians(errorsTotalDegrees), 2):.3f}. Saved to '{pathErrors}'.")
