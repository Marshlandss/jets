"""
Martijn Simon Soen Liong Oei, September 12026 H.E.
"""
# Imports: standard library
import ast
import time
# Imports: third-party
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM
import numpy as np
import pandas as pd
# Imports: first-party
from jets.config import (BORG_BOX_SIZE_MPC_H, BORG_COORDINATES_MINIMUM, BORG_NUMBER_OF_VOXELS, BORG_VOXEL_SIZE_MPC, DENSITY_MEAN_TODAY,
                         FILAMENT_NUMBER_OF_DRAWS, FILAMENT_RADIUS_CUTOUT, FILAMENT_TOLERANCE_REL, FILAMENT_WIDTH_WINDOW,
                         HOST_VELOCITY_DISPERSION, OMEGA_MATTER)
from jets.jet_utils import loadJetSystemNames
from jets.sphere_utils import axialSeparationCartesian, axisPrincipal, convertCartesianToSpherical, convertSphericalToCartesian


class FilamentOrientationFinder:
    """
    Find the 3D orientation of the Cosmic Web filament that runs through a given voxel of a density cube.
    Do so by maximizing the column density along a line segment through that voxel over a grid of orientations.
    Because a filament axis is undirected, only the upper hemisphere is sampled: azimuth in [0, 360) deg, altitude in [0, 90] deg.
    """
    def __init__(self, lambdaMax, # in 1
                       stepAngle, # in deg
                ):
        self.lambdaMax           = lambdaMax
        self.stepAngle           = stepAngle
        self.voxelRadius         = int(np.ceil(lambdaMax - .5))
        self.numberOfAzimuths    = int(360. / stepAngle)     # in 1
        self.numberOfAltitudes   = int(90.  / stepAngle) + 1 # in 1
        self.azimuths            = np.linspace(0., 360., num = self.numberOfAzimuths,  endpoint = False)
        self.altitudes           = np.linspace(0., 90.,  num = self.numberOfAltitudes, endpoint = True)

        altitudesLower           = np.maximum(self.altitudes - stepAngle * .5, 0.)
        altitudesUpper           = np.minimum(self.altitudes + stepAngle * .5, 90.)
        self.weightsSolidAngle   = np.sin(np.radians(altitudesUpper)) - np.sin(np.radians(altitudesLower)) # in 1; per altitude row, up to a constant

        azimuthsRadians          = np.radians(self.azimuths)
        altitudesRadians         = np.radians(self.altitudes)
        azimuthsCos              = np.cos(azimuthsRadians)
        azimuthsSin              = np.sin(azimuthsRadians)
        altitudesCos             = np.cos(altitudesRadians)
        altitudesSin             = np.sin(altitudesRadians)

        # Calculate, for each (altitude, azimuth) combination, the x-component of the corresponding unit vector.
        xsFilament               = altitudesCos[:, None] * azimuthsCos[None, :]
        # Calculate, for each (altitude, azimuth) combination, the y-component of the corresponding unit vector.
        ysFilament               = altitudesCos[:, None] * azimuthsSin[None, :]
        # Calculate, for each (altitude, azimuth) combination, the z-component of the corresponding unit vector.
        zsFilament               = altitudesSin[:, None] * np.ones_like(self.azimuths)[None, :]

        self.xsFilamentSign      = np.sign(xsFilament)
        self.ysFilamentSign      = np.sign(ysFilament)
        self.zsFilamentSign      = np.sign(zsFilament)

        jMax                     = int(np.floor(lambdaMax + .5))
        js                       = np.arange(1, jMax + 1)

        with np.errstate(divide = "ignore"): # A vanishing direction component gives an infinite crossing parameter, which is intended: the line segment never crosses a border perpendicular to that axis.
            self.lambdasCrossingX = ((2 * js[None, None, : ] - 1) / (2 * np.abs(xsFilament[ : , : , None]))).astype(np.float32)
            self.lambdasCrossingY = ((2 * js[None, None, : ] - 1) / (2 * np.abs(ysFilament[ : , : , None]))).astype(np.float32)
            self.lambdasCrossingZ = ((2 * js[None, None, : ] - 1) / (2 * np.abs(zsFilament[ : , : , None]))).astype(np.float32)

        # Initialize indices of the central voxel in a smaller 'cutout cube'.
        self.voxelIndicesCentre  = np.array([self.voxelRadius, self.voxelRadius, self.voxelRadius])

        # Initialize constants for column density calculation.
        self.metresPerMegaparsec = u.Mpc.to(u.m) # in 1


    def cutout(self, densities, voxelIndices):
        """
        Excise the (2 voxelRadius + 1)^3 cube centred on 'voxelIndices' from 'densities'.
        'densities' is indexed [iz, iy, ix] (BORG SDSS layout); 'voxelIndices' is (x, y, z), as in the Excel catalogue.
        """
        ix, iy, iz = voxelIndices
        r          = self.voxelRadius
        return densities[iz - r : iz + r + 1, iy - r : iy + r + 1, ix - r : ix + r + 1]


    def columnDensities(self, cutout):
        """
        Calculate the column density through the centre of 'cutout' for every orientation on the (altitude, azimuth) grid.

        For each orientation, a line segment passes through the centre of the central voxel and extends 'self.lambdaMax' voxel side
        lengths in both directions. The column density is the integral of the mass density along this segment, evaluated
        exactly for a piecewise-constant density field: each voxel the segment crosses contributes its density times the length
        of the segment inside it. The crossing points are precomputed in '__init__' and do not depend on the data.

        Parameters
        ----------
        cutout : array of shape (2 voxelRadius + 1,) * 3, indexed [iz, iy, ix]; mass density in units of the present-day
                 cosmic mean ('DENSITY_MEAN_TODAY'), as in the BORG SDSS cubes. Use 'cutout' to excise it from a full cube.

        Returns
        -------
        columnDensities : array of shape (numberOfAltitudes, numberOfAzimuths); column density (in g/m^2), with
                          columnDensities[i, j] corresponding to orientation ('altitudes[i]', 'azimuths[j]')
        """
        shapeExpected = (2 * self.voxelRadius + 1,) * 3
        if cutout.shape != shapeExpected:
            raise ValueError(f"The cutout's shape is {cutout.shape}, while {shapeExpected} was expected.")

        columnDensities = np.full((self.numberOfAltitudes, self.numberOfAzimuths), np.nan)

        for indexAltitude in range(self.numberOfAltitudes):
            for indexAzimuth in range(self.numberOfAzimuths):
                lambdasCrossingXCurrent = list(self.lambdasCrossingX[indexAltitude, indexAzimuth])
                lambdasCrossingYCurrent = list(self.lambdasCrossingY[indexAltitude, indexAzimuth])
                lambdasCrossingZCurrent = list(self.lambdasCrossingZ[indexAltitude, indexAzimuth])
                lambdaCrossingPrevious  = 0.
                voxelIndicesDeviation   = np.array([0, 0, 0])
                columnDensity           = 0.
                while lambdaCrossingPrevious < self.lambdaMax:
                    # Find the lambda value of the next border crossing.
                    lambdaCrossingNext = min(lambdasCrossingXCurrent[0], lambdasCrossingYCurrent[0], lambdasCrossingZCurrent[0])
                    # Calculate the lambda interval of the line segment in the current voxel(s).
                    lambdaInterval     = min(lambdaCrossingNext, self.lambdaMax) - lambdaCrossingPrevious
                    # Add the column density contributions of the current voxels.
                    columnDensity     += lambdaInterval * (cutout[tuple(self.voxelIndicesCentre + voxelIndicesDeviation)] + cutout[tuple(self.voxelIndicesCentre - voxelIndicesDeviation)])

                    if lambdaCrossingNext == lambdasCrossingXCurrent[0]:
                        lambdasCrossingXCurrent.pop(0)
                        indexChange = 2
                        signChange  = self.xsFilamentSign[indexAltitude, indexAzimuth]
                    elif lambdaCrossingNext == lambdasCrossingYCurrent[0]:
                        lambdasCrossingYCurrent.pop(0)
                        indexChange = 1
                        signChange  = self.ysFilamentSign[indexAltitude, indexAzimuth]
                    else:
                        lambdasCrossingZCurrent.pop(0)
                        indexChange = 0
                        signChange  = self.zsFilamentSign[indexAltitude, indexAzimuth]
                    voxelIndicesDeviation[indexChange] += 1 * signChange
                    lambdaCrossingPrevious = lambdaCrossingNext

                columnDensity *= BORG_VOXEL_SIZE_MPC * self.metresPerMegaparsec * DENSITY_MEAN_TODAY  # in g/m^2
                columnDensities[indexAltitude, indexAzimuth] = columnDensity
        return columnDensities


    def findBest(self, columnDensities):
        """
        Return (axis, columnDensityMax): the unit vector of the orientation with the highest column density, and that maximum.
        On ties, the first maximum in row-major order is returned (the same rule as the original strict '<' comparison).
        """
        columnDensityMax            = np.nanmax(columnDensities)

        indexAltitude, indexAzimuth = np.unravel_index(np.nanargmax(columnDensities), columnDensities.shape)
        axis                        = np.array(convertSphericalToCartesian(self.azimuths[indexAzimuth], self.altitudes[indexAltitude]))
        return axis, columnDensityMax


    def findBestPlateau(self, columnDensities, toleranceRelative = FILAMENT_TOLERANCE_REL):
        """
        Return (axis, columnDensityMax): the unit vector of the best-fitting filament orientation,
        defined as the principal axis of all orientations whose column density lies within 'toleranceRelative' of the maximum, and that maximum.
        On voxelized data the maximum is typically a flat plateau (all directions through the same voxels); 'findBest' returns
        an arbitrary point on it, this method its solid-angle-weighted centre. Orientations are axial, so the mean is the
        principal eigenvector of the weighted scatter matrix, not the vector mean (which would cancel opposite lobes).
        """
        columnDensityMax                = np.nanmax(columnDensities)

        # Find all upper-hemisphere vectors for which the column density is the maximum.
        indicesAltitude, indicesAzimuth = np.nonzero(columnDensities >= columnDensityMax * (1 - toleranceRelative))
        xs, ys, zs                      = convertSphericalToCartesian(self.azimuths[indicesAzimuth], self.altitudes[indicesAltitude])
        vectors                         = np.stack([xs, ys, zs], axis = 1)  # shape (n, 3)

        # Calculate the principal axis, weighting each orientation by the solid angle it represents.
        axis, _                         = axisPrincipal(vectors, self.weightsSolidAngle[indicesAltitude])

        return axis, columnDensityMax


def findFilamentOrientations(FOF, densities, voxelIndicesList):
    """
    Find the filament orientation of every jet system whose voxel coordinates are listed in 'voxelIndicesList'.
    Do so by maximizing the Cosmic Web column density through its host over all orientations on the (altitude, azimuth) grid of 'FOF'.

    Parameters
    ----------
    FOF              : FilamentOrientationFinder; determines the orientation grid and the integration length 'lambdaMax'
    densities        : array of shape (N, N, N), indexed [iz, iy, ix]; mass density in units of the present-day cosmic
                       mean, e.g. the BORG SDSS posterior mean cube or a single realization
    voxelIndicesList : sequence of length 'numberOfJetSystems'; the (x, y, z) voxel indices of each jet system's host

    Returns
    -------
    columnDensitiesAll  : array of shape (numberOfJetSystems, numberOfAltitudes, numberOfAzimuths); column density (in g/m^2)
    azimuthsBest        : array of shape (numberOfJetSystems,); azimuth        (in deg) of the best-fitting orientation
    altitudesBest       : array of shape (numberOfJetSystems,); altitude       (in deg) of the best-fitting orientation
    columnDensitiesBest : array of shape (numberOfJetSystems,); column density (in g/m^2) at that orientation
    """
    numberOfJetSystems  = len(voxelIndicesList) # in 1

    columnDensitiesAll  = np.full((numberOfJetSystems, FOF.numberOfAltitudes, FOF.numberOfAzimuths), np.nan) # in g/m^2
    azimuthsBest        = np.full(numberOfJetSystems, np.nan) # in deg
    altitudesBest       = np.full(numberOfJetSystems, np.nan) # in deg
    columnDensitiesBest = np.full(numberOfJetSystems, np.nan) # in g/m^2
    timeStart           = time.perf_counter()                 # in s
    lengthLine          = 0                                   # in 1; length of the previous progress line
    for indexJetSystem, voxelIndices in enumerate(voxelIndicesList):
        columnDensitiesAll [indexJetSystem] = FOF.columnDensities(FOF.cutout(densities, voxelIndices))
        axisBest, columnDensityBest         = FOF.findBestPlateau(columnDensitiesAll[indexJetSystem])
        azimuthBest, altitudeBest           = convertCartesianToSpherical(*axisBest)
        azimuthsBest       [indexJetSystem] = azimuthBest
        altitudesBest      [indexJetSystem] = altitudeBest
        columnDensitiesBest[indexJetSystem] = columnDensityBest

        # Report progress on a single, self-overwriting line.
        numberDone  = indexJetSystem + 1  # in 1
        timeElapsed = time.perf_counter() - timeStart # in s
        timeLeft    = timeElapsed / numberDone * (numberOfJetSystems - numberDone) # in s
        line        = (f"    Jet system {numberDone} of {numberOfJetSystems} ({100 * numberDone / numberOfJetSystems:.0f}%): "
                       f"{timeElapsed:.0f} s elapsed, {timeLeft:.0f} s left")
        print("\r" + line.ljust(lengthLine), end = "\n" if numberDone == numberOfJetSystems else "", flush = True)
        lengthLine = len(line)

    return columnDensitiesAll, azimuthsBest, altitudesBest, columnDensitiesBest


def offsetsCutout(radiusCutout):
    """
    Return the offsets of the voxel centres of a cutout of (2 'radiusCutout' + 1)^3 voxels from the centre of its central voxel.

    Parameters
    ----------
    radiusCutout : int; half-width of the cutout, in voxel side lengths

    Returns
    -------
    array of shape ((2 'radiusCutout' + 1)^3, 3); offsets (x, y, z), in voxel side lengths, in the order of 'cutout.ravel()'
    for a cutout indexed [iz, iy, ix]
    """
    offsets    = np.arange(-radiusCutout, radiusCutout + 1)              # in voxel side lengths
    zs, ys, xs = np.meshgrid(offsets, offsets, offsets, indexing = "ij") # matches the [iz, iy, ix] indexing
    return np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis = 1).astype(float)


def cutoutCube(densities, voxelIndices, radiusCutout):
    """
    Excise the (2 'radiusCutout' + 1)^3 voxels centred on 'voxelIndices' from 'densities'.
    Unlike 'FilamentOrientationFinder.cutout', raise a ValueError if the cutout would extend beyond the cube.

    Parameters
    ----------
    densities    : array of shape (Nz, Ny, Nx), indexed [iz, iy, ix]
    voxelIndices : sequence of length 3; (x, y, z) indices of the central voxel, as in the Excel catalogues
    radiusCutout : int; half-width of the cutout, in voxel side lengths

    Returns
    -------
    array of shape (2 'radiusCutout' + 1,) * 3, indexed [iz, iy, ix]
    """
    ix, iy, iz = voxelIndices
    r          = radiusCutout
    for index, numberOfVoxels in zip((iz, iy, ix), densities.shape):
        if index - r < 0 or index + r >= numberOfVoxels:
            raise ValueError(f"The cutout around voxel {tuple(voxelIndices)} extends beyond the cube.")
    return densities[iz - r : iz + r + 1, iy - r : iy + r + 1, ix - r : ix + r + 1]


def positionsBox(rightAscensions, declinations, redshifts, velocityDispersion = HOST_VELOCITY_DISPERSION):
    """
    Place host galaxies in the BORG SDSS box at their redshift-space comoving positions, with the cosmology and box geometry
    of Jasche et al. (12015) (their Appendix B for the Cartesian frame), and convert a line-of-sight peculiar velocity
    dispersion into a comoving line-of-sight shift.

    Parameters
    ----------
    rightAscensions    : array of shape (n,); in deg
    declinations       : array of shape (n,); in deg
    redshifts          : array of shape (n,); in 1
    velocityDispersion : float; line-of-sight peculiar velocity dispersion, in km/s

    Returns
    -------
    positions    : array of shape (n, 3); (x, y, z) in voxel coordinates, in which voxel (ix, iy, iz) has its centre at
                   (ix, iy, iz), so that np.floor(positions + .5) gives the catalogues' 'voxel_index_d (x,y,z)'
    linesOfSight : array of shape (n, 3); Cartesian unit vectors (x, y, z), pointing away from the observer
    widthsShift  : array of shape (n,); comoving line-of-sight shift (1 + z) v / H(z) for v = 'velocityDispersion',
                   in voxel side lengths
    """
    redshifts    = np.asarray(redshifts, dtype = float)
    cosmology    = FlatLambdaCDM(H0 = 100., Om0 = OMEGA_MATTER)                               # distances in Mpc/h
    sizeVoxel    = BORG_BOX_SIZE_MPC_H / BORG_NUMBER_OF_VOXELS                                  # in Mpc/h
    linesOfSight = np.stack(convertSphericalToCartesian(rightAscensions, declinations), axis = 1)
    distances    = cosmology.comoving_distance(redshifts).value                                 # in Mpc/h
    positions    = (distances[ : , None] * linesOfSight - np.array(BORG_COORDINATES_MINIMUM)) / sizeVoxel - .5 # in voxel side lengths
    widthsShift  = velocityDispersion * (1 + redshifts) / (100. * cosmology.efunc(redshifts)) / sizeVoxel     # in voxel side lengths
    return positions, linesOfSight, widthsShift


def axisSecondMoment(densities, positionHost, widthWindow = FILAMENT_WIDTH_WINDOW, radiusCutout = FILAMENT_RADIUS_CUTOUT):
    """
    Estimate the axis of the filament around 'positionHost' as the principal axis of the density-weighted second-moment
    tensor of the voxel centres about their weighted centre of mass, C = sum w rho (r - rBar)(r - rBar)^T, where r is the
    offset of a voxel centre from the host, w = exp(-|r|^2 / (2 'widthWindow'^2)) an isotropic Gaussian window centred
    on the host, and rBar = sum w rho r / sum w rho. Centring on rBar rather than on the host keeps a lopsided mass
    distribution within the window (e.g. a filament spine beside the host) from pulling the axis towards it.

    Parameters
    ----------
    densities    : array of shape (N, N, N), indexed [iz, iy, ix]; mass density in units of the present-day cosmic mean
    positionHost : array of shape (3,); host position (x, y, z) in voxel coordinates, as returned by 'positionsBox'
    widthWindow  : float; standard deviation of the Gaussian window, in voxel side lengths
    radiusCutout : int; half-width of the cutout around the host voxel, in voxel side lengths

    Returns
    -------
    axis        : array of shape (3,); Cartesian unit vector (x, y, z) with a non-negative z-component
    eigenvalues : array of shape (3,); eigenvalues of C in ascending order, in voxel side lengths squared (times the summed weight)
    """
    voxelIndices = np.floor(positionHost + .5).astype(int)                     # (x, y, z) of the host voxel
    offsets      = offsetsCutout(radiusCutout) + (voxelIndices - positionHost) # in voxel side lengths; from the host
    weights      = (cutoutCube(densities, voxelIndices, radiusCutout).ravel()
                    * np.exp(-np.sum(np.square(offsets), axis = 1) / (2 * widthWindow ** 2))) # in 1
    centreOfMass = weights @ offsets / np.sum(weights)                         # in voxel side lengths
    return axisPrincipal(offsets - centreOfMass, weights)


def axesSecondMomentDraws(densities, positionHost, lineOfSight, widthShift, RNG, numberOfDraws = FILAMENT_NUMBER_OF_DRAWS,
                          radiusCutout = FILAMENT_RADIUS_CUTOUT):
    """
    Sample how the host's line-of-sight position uncertainty affects its filament axis: shift the host along 'lineOfSight'
    by Gaussian draws of standard deviation 'widthShift', and estimate the axis of each draw with 'axisSecondMoment'.
    A draw whose cutout would extend beyond the cube is drawn again, so that near a box face the shifts follow a truncated
    Gaussian. The draws serve to estimate the localization error only: averaging them into an axis would tilt it towards
    the line of sight, as structures elongated along the line of sight stay in the window for more draws.

    Parameters
    ----------
    densities     : array of shape (N, N, N), indexed [iz, iy, ix]; mass density in units of the present-day cosmic mean
    positionHost  : array of shape (3,); host position (x, y, z) in voxel coordinates, as returned by 'positionsBox'
    lineOfSight   : array of shape (3,); Cartesian unit vector (x, y, z)
    widthShift    : float; standard deviation of the line-of-sight shift, in voxel side lengths
    RNG           : numpy.random.Generator
    numberOfDraws : int; number of draws
    radiusCutout  : int; half-width of the cutout around the host voxel, in voxel side lengths

    Returns
    -------
    axesDraws : array of shape ('numberOfDraws', 3); Cartesian unit vectors (x, y, z), the axis of each draw
    """
    numberOfVoxels = np.array(densities.shape[ : : -1]) # (Nx, Ny, Nz), matching (x, y, z) voxel indices
    axesDraws      = np.full((numberOfDraws, 3), np.nan)
    for indexDraw in range(numberOfDraws):
        while True:
            position     = positionHost + RNG.normal(scale = widthShift) * lineOfSight # in voxel side lengths
            voxelIndices = np.floor(position + .5).astype(int)
            if np.all(voxelIndices - radiusCutout >= 0) and np.all(voxelIndices + radiusCutout < numberOfVoxels):
                break
        axesDraws[indexDraw], _ = axisSecondMoment(densities, position, radiusCutout = radiusCutout)
    return axesDraws


def findFilamentOrientationsSecondMoment(densities, positions, linesOfSight, widthsShift, RNG, numberOfDraws = FILAMENT_NUMBER_OF_DRAWS):
    """
    Find the filament orientation around every host with 'axisSecondMoment', at the host's redshift-space position, and
    estimate the host localization error from line-of-sight shifts with 'axesSecondMomentDraws'.

    Parameters
    ----------
    densities     : array of shape (N, N, N), indexed [iz, iy, ix]; mass density in units of the present-day cosmic mean,
                    e.g. the BORG SDSS posterior mean cube or a single realization
    positions     : array of shape (numberOfJetSystems, 3); host positions, as returned by 'positionsBox'
    linesOfSight  : array of shape (numberOfJetSystems, 3); as returned by 'positionsBox'
    widthsShift   : array of shape (numberOfJetSystems,); as returned by 'positionsBox', in voxel side lengths
    RNG           : numpy.random.Generator
    numberOfDraws : int; peculiar velocity draws per host

    Returns
    -------
    axes               : array of shape (numberOfJetSystems, 3); Cartesian unit vectors with a non-negative z-component,
                         at the redshift-space host positions
    axesDraws          : array of shape (numberOfJetSystems, 'numberOfDraws', 3); the axis of each line-of-sight draw
    eigenvalues        : array of shape (numberOfJetSystems, 3); eigenvalues of the second-moment tensor at the
                         redshift-space host position, ascending, normalized to unit sum (in 1); a line-like mass
                         distribution has one dominant eigenvalue
    errorsLocalization : array of shape (numberOfJetSystems,); median angle between the draws' axes and 'axes', in deg
    """
    numberOfJetSystems = len(positions) # in 1
    axes               = np.full((numberOfJetSystems, 3), np.nan)
    axesDraws          = np.full((numberOfJetSystems, numberOfDraws, 3), np.nan)
    eigenvalues        = np.full((numberOfJetSystems, 3), np.nan)
    for indexJetSystem in range(numberOfJetSystems):
        axes[indexJetSystem], eigenvaluesHost = axisSecondMoment(densities, positions[indexJetSystem])
        eigenvalues[indexJetSystem] = eigenvaluesHost / np.sum(eigenvaluesHost)
        axesDraws[indexJetSystem]   = axesSecondMomentDraws(densities, positions[indexJetSystem], linesOfSight[indexJetSystem],
                                                            widthsShift[indexJetSystem], RNG, numberOfDraws)
    errorsLocalization = np.median(axialSeparationCartesian(axesDraws, axes[ : , None]), axis = 1) # in deg
    return axes, axesDraws, eigenvalues, errorsLocalization


def writeFilamentOrientations(pathExcel, azimuthsBest, altitudesBest, columnDensitiesBest, method):
    """
    Add best filament orientations to the jet system catalogue at 'pathExcel'.
    'method' is "d" (direct) or "a" (adjusted).
    """
    xs, ys, zs = convertSphericalToCartesian(azimuthsBest, altitudesBest)
    dataFrame  = pd.read_excel(pathExcel)
    dataFrame[f"best_angle_{method} (az,alt)(deg)"]     = [f"[{az:.3f}, {alt:.3f}]" for az, alt in zip(azimuthsBest, altitudesBest)]
    dataFrame[f"cartesian_best_angle_{method} (x,y,z)"] = [f"[{x:.5f}, {y:.5f}, {z:.5f}]" for x, y, z in zip(xs, ys, zs)]
    dataFrame[f"column_density_{method} (g/m^2)"]       = np.round(columnDensitiesBest, 3)
    dataFrame.to_excel(pathExcel, index = False)


def writeFilamentOrientationsSecondMoment(pathExcel, axes, eigenvalues, errorsLocalization):
    """
    Add second-moment filament orientations, labelled "s", to the jet system catalogue at 'pathExcel', next to the column
    density ones ("d" and "a"). 'loadFilamentAxes(pathExcel, "s")' reads them back.

    Parameters
    ----------
    pathExcel          : path to an Excel catalogue listing the jet systems in the order of the other arguments
    axes               : array of shape (numberOfJetSystems, 3); Cartesian unit vectors
    eigenvalues        : array of shape (numberOfJetSystems, 3); normalized eigenvalues, in 1
    errorsLocalization : array of shape (numberOfJetSystems,); in deg
    """
    azimuths, altitudes = convertCartesianToSpherical(axes[ : , 0], axes[ : , 1], axes[ : , 2])
    dataFrame = pd.read_excel(pathExcel)
    dataFrame["best_angle_s (az,alt)(deg)"]     = [f"[{az:.3f}, {alt:.3f}]" for az, alt in zip(azimuths, altitudes)]
    dataFrame["cartesian_best_angle_s (x,y,z)"] = [f"[{x:.5f}, {y:.5f}, {z:.5f}]" for x, y, z in axes]
    dataFrame["eigenvalues_s (1)"]              = [f"[{a:.5f}, {b:.5f}, {c:.5f}]" for a, b, c in eigenvalues]
    dataFrame["localization_error_s (deg)"]     = np.round(errorsLocalization, 3)
    dataFrame.to_excel(pathExcel, index = False)


def loadVoxelIndicesList(pathExcel, method):
    """
    Load the (x, y, z) voxel indices of the jet system hosts from the catalogue at 'pathExcel'.
    'method' is "d" (direct) or "a" (adjusted).

    Return a list of 1D NumPy arrays. Each array contains three indices.
    """
    dataFrame  = pd.read_excel(pathExcel)
    return [np.array(ast.literal_eval(string)) for string in dataFrame[f"voxel_index_{method} (x,y,z)"]]


def loadFilamentAxes(pathExcel, method):
    """
    Load the best-fitting filament axes from the catalogue at 'pathExcel'.
    'method' is "d" (direct) or "a" (adjusted) for the column density estimator, or "s" for the second-moment estimator.
    The axes are rebuilt from the stored azimuths and altitudes rather than read from the stored Cartesian components,
    so that they are of unit length to machine precision. Axes are undirected, so the sign is arbitrary.

    Returns
    -------
    array of shape (numberOfJetSystems, 3); Cartesian unit vectors
    """
    dataFrame = pd.read_excel(pathExcel)
    angles    = np.array([ast.literal_eval(string) for string in dataFrame[f"best_angle_{method} (az,alt)(deg)"]])
    return np.stack(convertSphericalToCartesian(angles[ : , 0], angles[ : , 1]), axis = 1)


def loadFilamentAxesRealizations(pathsCatalogue, methods, namesReference):
    """
    Load the best-fitting filament axes from the BORG SDSS realization catalogues at 'pathsCatalogue', for each method in 'methods'.
    Every catalogue must list the jet systems of 'namesReference' (typically those of the mean cube catalogue) in the same order;
    if one does not, raise a ValueError rather than silently pairing axes of different jet systems.

    Parameters
    ----------
    pathsCatalogue : sequence of length 'numberOfRealizations'; paths to the realization catalogues
    methods        : sequence of length 'numberOfMethods'; host galaxy localization methods, each "d" (direct) or "a" (adjusted)
    namesReference : array of shape (numberOfJetSystems,); jet system designations, as returned by 'loadJetSystemNames'

    Returns
    -------
    array of shape (numberOfJetSystems, numberOfRealizations, numberOfMethods, 3); Cartesian unit vectors, indexed
    [jet system, realization, localization method]. Axes are undirected, so the sign is arbitrary.
    """
    axes = np.full((len(namesReference), len(pathsCatalogue), len(methods), 3), np.nan)
    for i, pathCatalogue in enumerate(pathsCatalogue):
        if not np.array_equal(loadJetSystemNames(pathCatalogue), namesReference):
            raise ValueError(f"'{pathCatalogue.name}' does not list the reference jet systems in the reference order.")

        print(f"Loading '{pathCatalogue.name}' ({i + 1} of {len(pathsCatalogue)})...")
        for j, method in enumerate(methods):
            axes[ : , i, j] = loadFilamentAxes(pathCatalogue, method)
    return axes
