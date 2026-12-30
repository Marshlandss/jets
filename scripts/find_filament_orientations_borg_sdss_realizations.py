"""
Find the Cosmic Web filament orientations of jet systems, using 'BORG_NUMBER_OF_REALIZATIONS' BORG SDSS posterior realizations.

The second-moment estimator (method "s") is evaluated at each host's redshift-space position, which does not depend on
the realization. Its localization error follows from line-of-sight shifts drawn for a peculiar velocity dispersion of
'HOST_VELOCITY_DISPERSION', anew in every realization. The column density estimator is slow, and is rerun only for the
host galaxy localization methods listed in 'labelsMethodColumnDensity': "d" (direct) or "a" (adjusted; retired).
"""
# Imports: third-party
import h5py
import numpy as np
import pandas as pd
# Imports: first-party
from jets.config import (FILAMENT_LAMBDA_MAX, FILAMENT_ANGLE_STEP, FILAMENT_NUMBER_OF_DRAWS, BORG_NUMBER_OF_REALIZATIONS,
                         BORG_INDEX_REALIZATION_START, BORG_INDEX_REALIZATION_STEP, SAMPLES, SEED)
from jets.filament_orientation import (FilamentOrientationFinder, findFilamentOrientations, findFilamentOrientationsSecondMoment,
                                       loadVoxelIndicesList, positionsBox, writeFilamentOrientations, writeFilamentOrientationsSecondMoment)
from jets.jet_utils import loadJetSystemNames, loadRedshifts
from jets.paths import DIR_INPUT, DIR_OUTPUT

# Initialize settings.
labelsSample              = ("Mpc", "kpc")
labelsMethodColumnDensity = () # e.g. ("d",) to rerun the column density estimator for the direct method

# Initialize filament orientation finding.
FOF          = FilamentOrientationFinder(FILAMENT_LAMBDA_MAX, FILAMENT_ANGLE_STEP)
RNG          = np.random.default_rng(SEED)

# Place the hosts of each sample in the box once, at their redshift-space positions, using the mean cube catalogue's order.
namesReference, positions, linesOfSight, widthsShift, axesDraws = {}, {}, {}, {}, {}
for labelSample in labelsSample:
    pathExcelMean               = DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_mean.xlsx"
    catalogueMean               = pd.read_excel(pathExcelMean)
    namesReference[labelSample] = loadJetSystemNames(pathExcelMean)
    rightAscensions             = catalogueMean["right_ascension (deg)"].to_numpy() # in deg
    declinations                = catalogueMean["declination (deg)"].to_numpy()     # in deg
    redshifts                   = loadRedshifts(DIR_INPUT / "catalogues" / SAMPLES[labelSample]["nameCatalogue"],
                                                SAMPLES[labelSample]["namesColumn"], rightAscensions, declinations)
    positions[labelSample], linesOfSight[labelSample], widthsShift[labelSample] = positionsBox(rightAscensions, declinations, redshifts)
    axesDraws[labelSample]      = np.full((len(redshifts), BORG_NUMBER_OF_REALIZATIONS, FILAMENT_NUMBER_OF_DRAWS, 3), np.nan, dtype = np.float32)

for i in range(BORG_NUMBER_OF_REALIZATIONS):
    indexRealization = BORG_INDEX_REALIZATION_START + i * BORG_INDEX_REALIZATION_STEP
    pathDensities    = DIR_INPUT / "reconstructions" / f"final_density_{indexRealization}.h5"
    print(f"Working on realization {indexRealization} ({i + 1} of {BORG_NUMBER_OF_REALIZATIONS})...")

    # Load the BORG SDSS realization.
    with h5py.File(pathDensities, "r") as file:
        densitiesRealization = file["scalars"]["field"][()] + 1 # in today's mean matter density

    for labelSample in labelsSample:
        pathExcel = DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_{indexRealization}.xlsx"
        if not np.array_equal(loadJetSystemNames(pathExcel), namesReference[labelSample]):
            raise ValueError(f"'{pathExcel.name}' does not list the mean cube catalogue's jet systems in the same order.")

        print(f"  Finding filament orientations for sample '{labelSample}', method 's'...")
        axes, axesDraws[labelSample][ : , i], eigenvalues, errorsLocalization = findFilamentOrientationsSecondMoment(
            densitiesRealization, positions[labelSample], linesOfSight[labelSample], widthsShift[labelSample], RNG)
        writeFilamentOrientationsSecondMoment(pathExcel, axes, eigenvalues, errorsLocalization)

        for labelMethod in labelsMethodColumnDensity:
            print(f"  Finding filament orientations for sample '{labelSample}', method '{labelMethod}'...")
            # For the adjusted method, host galaxy localization is density realization–dependent,
            # and thus voxel indices must be loaded in the loop over realizations.
            voxelIndicesList = loadVoxelIndicesList(pathExcel, labelMethod)
            _, azimuthsBest, altitudesBest, columnDensitiesBest = findFilamentOrientations(FOF, densitiesRealization, voxelIndicesList)
            writeFilamentOrientations(pathExcel, azimuthsBest, altitudesBest, columnDensitiesBest, labelMethod)
        print(f"  Saved filament orientations to '{pathExcel}'.")

# Save the axes of the line-of-sight draws, for the localization–posterior error budget.
for labelSample in labelsSample:
    pathDraws = DIR_OUTPUT / f"filament_axes_draws_{labelSample}_realizations_s.npy"
    np.save(pathDraws, axesDraws[labelSample])
    print(f"Saved the axes of the line-of-sight draws, indexed [jet system, realization, draw, component], to '{pathDraws}'.")
