"""
Estimate the voxelization error of the second-moment filament orientation estimator (method "s"): run synthetic straight
filaments with a beta-profile cross-section, with random orientations, through hosts at random positions within a BORG
voxel; degrade them to BORG resolution; and measure the angle between the true axis and the axis that 'axisSecondMoment'
finds at the host. As the host lies on the filament spine, the error reflects the lattice alone; host localization is
accounted for by 'find_filament_orientation_errors_localization_posterior.py'.
"""
# Imports: third-party
import numpy as np
# Imports: first-party
from jets.config import BORG_VOXEL_SIZE_MPC, DENSITY_MEAN_TODAY, FILAMENT_NUMBER_OF_SIMULATIONS, FILAMENT_RADIUS_CUTOUT, SEED
from jets.filament_orientation import axisSecondMoment
from jets.filament_simulation import cubeAverageDown, cubeGenerateFilamentProfileBeta
from jets.paths import DIR_OUTPUT

# Initialize settings.
labelMethod           = "s"                            # filament orientation estimator
numberOfVoxelsCoarse  = 2 * FILAMENT_RADIUS_CUTOUT + 1 # in 1; per side; the estimator's cutout around the host voxel
numberOfCellsPerVoxel = 15                             # in 1; per side; fine cells per BORG voxel
pathErrors            = DIR_OUTPUT / f"filament_orientation_errors_voxelization_{FILAMENT_NUMBER_OF_SIMULATIONS}_{labelMethod}.npy"

RNG           = np.random.default_rng(SEED)
errorsAngular = np.full(FILAMENT_NUMBER_OF_SIMULATIONS, np.nan) # in deg
for i in range(FILAMENT_NUMBER_OF_SIMULATIONS):
    # Place the host at a random position within the central voxel, and run a filament with a random orientation through it.
    offsetHost = RNG.uniform(-.5, .5, size = 3) # in voxel side lengths; from the centre of the central voxel
    cube, axis, _ = cubeGenerateFilamentProfileBeta(numberOfVoxelsCoarse * numberOfCellsPerVoxel, numberOfVoxelsCoarse, RNG,
                                                    offset = offsetHost * BORG_VOXEL_SIZE_MPC)

    # Degrade the filament to BORG resolution, in units of the present-day cosmic mean density. The synthetic cube is
    # indexed [ix, iy, iz]; 'axisSecondMoment' expects [iz, iy, ix].
    densities        = np.transpose(cubeAverageDown(cube, numberOfVoxelsCoarse), (2, 1, 0)) / DENSITY_MEAN_TODAY # in 1
    axisBest, _      = axisSecondMoment(densities, FILAMENT_RADIUS_CUTOUT + offsetHost)
    errorsAngular[i] = np.degrees(np.arccos(np.clip(np.abs(axisBest @ axis), 0, 1)))                             # in deg

    if (i + 1) % 1000 == 0:
        print(f"Simulation {i + 1} of {FILAMENT_NUMBER_OF_SIMULATIONS}: median error so far {np.nanmedian(errorsAngular):.2f} deg")

# Save angular errors.
np.save(pathErrors, errorsAngular)
print(f"Error {np.median(errorsAngular):.2f} deg (median), {np.percentile(errorsAngular, 90):.2f} deg (90th percentile). "
      f"Saved to '{pathErrors}'.")
