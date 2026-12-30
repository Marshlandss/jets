"""
Find the Cosmic Web filament orientations of jet systems, using the BORG SDSS posterior mean density cube.

The second-moment estimator (method "s") is evaluated at each host's redshift-space position. Its localization error
follows from line-of-sight shifts drawn for a peculiar velocity dispersion of 'HOST_VELOCITY_DISPERSION'.
The column density estimator is slow, and is rerun only for the host galaxy localization methods listed in
'labelsMethodColumnDensity': "d" (direct) or "a" (adjusted; retired). Its columns stay in the catalogues for comparison.
"""
# Imports: third-party
import numpy as np
import pandas as pd
# Imports: first-party
from jets.config import FILAMENT_LAMBDA_MAX, FILAMENT_ANGLE_STEP, SAMPLES, SEED
from jets.filament_orientation import (FilamentOrientationFinder, findFilamentOrientations, findFilamentOrientationsSecondMoment,
                                       loadVoxelIndicesList, positionsBox, writeFilamentOrientations, writeFilamentOrientationsSecondMoment)
from jets.jet_utils import loadRedshifts
from jets.paths import DIR_INPUT, DIR_OUTPUT

# Initialize settings.
labelsSample              = ("Mpc", "kpc")
labelsMethodColumnDensity = () # e.g. ("d",) to rerun the column density estimator for the direct method

# Initialize paths.
pathDensities = DIR_INPUT / "reconstructions" / "borg_sdss_density.npz"

# Initialize filament orientation finding.
FOF           = FilamentOrientationFinder(FILAMENT_LAMBDA_MAX, FILAMENT_ANGLE_STEP)
RNG           = np.random.default_rng(SEED)

# Load the BORG SDSS posterior mean.
densitiesMean = np.load(pathDensities)["mean"] + 1 # in today's mean matter density
print(f"Loaded density cube of shape {densitiesMean.shape}; mean {np.mean(densitiesMean):.3f}, range [{np.amin(densitiesMean):.3f}, {np.amax(densitiesMean):.3f}].")

for labelSample in labelsSample:
    pathExcel = DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_mean.xlsx"

    # Place the hosts in the box, at their redshift-space positions; redshifts come from the sample's jet system catalogue.
    catalogue                            = pd.read_excel(pathExcel)
    rightAscensions                      = catalogue["right_ascension (deg)"].to_numpy() # in deg
    declinations                         = catalogue["declination (deg)"].to_numpy()     # in deg
    redshifts                            = loadRedshifts(DIR_INPUT / "catalogues" / SAMPLES[labelSample]["nameCatalogue"],
                                                         SAMPLES[labelSample]["namesColumn"], rightAscensions, declinations)
    positions, linesOfSight, widthsShift = positionsBox(rightAscensions, declinations, redshifts)

    # Find the second-moment orientations and their localization errors.
    print(f"Finding filament orientations for sample '{labelSample}', method 's'...")
    axes, axesDraws, eigenvalues, errorsLocalization = findFilamentOrientationsSecondMoment(densitiesMean, positions, linesOfSight, widthsShift, RNG)
    pathDraws = DIR_OUTPUT / f"filament_axes_draws_{labelSample}_mean_s.npy"
    np.save(pathDraws, axesDraws.astype(np.float32))
    writeFilamentOrientationsSecondMoment(pathExcel, axes, eigenvalues, errorsLocalization)
    print(f"Saved filament orientations (method 's') to '{pathExcel}', and the axes of their line-of-sight draws to '{pathDraws}'.")

    for labelMethod in labelsMethodColumnDensity:
        print(f"Finding filament orientations for sample '{labelSample}', method '{labelMethod}'...")
        # Load all host galaxy voxel indices.
        voxelIndicesList = loadVoxelIndicesList(pathExcel, labelMethod)
        # Find all column densities and best orientations.
        columnDensitiesAll, azimuthsBest, altitudesBest, columnDensitiesBest = findFilamentOrientations(FOF, densitiesMean, voxelIndicesList)
        # Save all column densities.
        pathColumnDensities = DIR_OUTPUT / f"column_densities_{labelSample}_mean_{labelMethod}.npy"
        np.save(pathColumnDensities, columnDensitiesAll.astype(np.float32))
        print(f"Saved column densities to '{pathColumnDensities}'.")
        # Save best orientations.
        writeFilamentOrientations(pathExcel, azimuthsBest, altitudesBest, columnDensitiesBest, labelMethod)
        print(f"Saved filament orientations (method '{labelMethod}') to '{pathExcel}'.")
