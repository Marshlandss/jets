"""
Martijn Oei & Ruby Yao, September 12026
"""
# Imports: third-party
import numpy as np
import pandas as pd
from scipy import stats
# Imports: first-party
from jets.filament_orientation import loadFilamentAxes
from jets.jet_utils import loadPositionAnglesJet


def convertCartesianToPositionAngles(axes, rightAscensions, declinations):
    """
    Project 3D axes onto the plane of the sky at the host galaxies at ('rightAscensions', 'declinations'), and return the
    position angles of the projections, measured from north through east (Eqs. 2-6 of the paper). Axes are undirected, so
    their position angles lie in [0, 180). An axis along the line of sight has no projection, and gets NaN.

    Parameters
    ----------
    axes            : array of shape (n, 3); Cartesian vectors (x, y, z) in the equatorial frame of BORG SDSS, of any length
    rightAscensions : array of shape (n,); in deg
    declinations    : array of shape (n,); in deg

    Returns
    -------
    array of shape (n,); position angles, in deg, in [0, 180)
    """
    alphas       = np.radians(rightAscensions) # in rad
    deltas       = np.radians(declinations)    # in rad
    linesOfSight = np.stack([ np.cos(deltas) * np.cos(alphas),  np.cos(deltas) * np.sin(alphas), np.sin(deltas)], axis = 1)
    norths       = np.stack([-np.sin(deltas) * np.cos(alphas), -np.sin(deltas) * np.sin(alphas), np.cos(deltas)], axis = 1)
    projections  = axes - np.sum(axes * linesOfSight, axis = 1)[ : , None] * linesOfSight
    projections  = projections / np.linalg.norm(projections, axis = 1)[ : , None]
    signs        = np.sign(np.sum(np.cross(projections, norths) * linesOfSight, axis = 1))
    return np.degrees(signs * np.arccos(np.clip(np.sum(projections * norths, axis = 1), -1, 1))) % 180


def calculateAPADs(positionAngles1, positionAngles2):
    """
    Return the absolute position angle differences (APADs) between two sets of undirected position angles: the smallest
    angle between the two orientations on the sky.

    Parameters
    ----------
    positionAngles1 : array of shape (n,); in deg, in any range
    positionAngles2 : array of shape (n,); in deg, in any range

    Returns
    -------
    array of shape (n,); APADs, in deg, in [0, 90]
    """
    differences = np.abs(positionAngles1 - positionAngles2) % 180 # in deg
    return np.minimum(differences, 180 - differences)


def loadAPADs(pathCatalogueFilament, pathCatalogueJet, method):
    """
    Calculate the APADs of the jet systems of the catalogue at 'pathCatalogueFilament', from its filament axes of method
    'method' and from the jet position angles in the catalogue at 'pathCatalogueJet', and load which hosts are BCGs.

    Parameters
    ----------
    pathCatalogueFilament : path to a sample's filament catalogue, with the column 'is_bcg' (from 'find_bcg_hosts.py')
    pathCatalogueJet      : path to the jet position angle catalogue, as read by 'loadPositionAnglesJet'
    method                : str; filament orientation method, as read by 'loadFilamentAxes'

    Returns
    -------
    APADs   : array of shape (n,); in deg, in [0, 90]; in the order of the filament catalogue
    areBCGs : array of shape (n,); bool
    """
    catalogue              = pd.read_excel(pathCatalogueFilament)
    rightAscensions        = catalogue["right_ascension (deg)"].to_numpy() # in deg
    declinations           = catalogue["declination (deg)"].to_numpy()     # in deg
    axes                   = loadFilamentAxes(pathCatalogueFilament, method)
    positionAnglesJet      = loadPositionAnglesJet(pathCatalogueJet, rightAscensions, declinations) # in deg
    positionAnglesFilament = convertCartesianToPositionAngles(axes, rightAscensions, declinations)  # in deg
    return calculateAPADs(positionAnglesJet, positionAnglesFilament), catalogue["is_bcg"].to_numpy(dtype = bool)


def calculateScoreV(APADs):
    """
    Return V = -sqrt(2N) <cos 2 APAD>, the V-test statistic (Durand & Greenwood 11958) for the doubled APADs about 2 x 90 deg.
    For uniformly distributed APADs, V is standard normal (asymptotically); an excess of jets perpendicular to their filaments
    makes it positive.

    Parameters
    ----------
    APADs : array of shape (n,); in deg

    Returns
    -------
    float; V, in 1
    """
    return -np.sqrt(2 * len(APADs)) * np.mean(np.cos(np.radians(2 * APADs)))


def testUniformityAPADs(APADs):
    """
    Test the null hypothesis that 'APADs' are uniformly distributed on [0, 90] deg, and return the p-values of four tests:
    the V-test (one-sided, against an excess of perpendicular jets and filaments), the Kolmogorov--Smirnov test
    (two-sided), the Cramer--von Mises test, and the binomial test of the number of APADs above 45 deg (two-sided).
    The last three reproduce the p-values of the published Table 1 from its APADs.

    Parameters
    ----------
    APADs : array of shape (n,); in deg, in [0, 90]

    Returns
    -------
    dict; test name : p-value, in 1
    """
    distributionUniform = stats.uniform(0, 90)
    return {"V-test"             : stats.norm.sf(calculateScoreV(APADs)),
            "Kolmogorov-Smirnov" : stats.kstest(APADs, distributionUniform.cdf).pvalue,
            "Cramer-von Mises"   : stats.cramervonmises(APADs, distributionUniform.cdf).pvalue,
            "binomial"           : stats.binomtest(int(np.sum(APADs > 45)), len(APADs), .5).pvalue}


class PADifferencesInferrer:
    """
    """
    def __init__(self, numberOfSamples):
        """
        """
        self.numberOfSamples = numberOfSamples


    def samplePAsDeltaAbs(self, kappaJ = 0, kappaF = np.inf, distributionJ = "Watson", distributionF = "Watson"):
        """
        """
        print("kappaJ = ", kappaJ, "kappaF = ", kappaF)
        if (distributionJ == "Watson"):
            self.ZsJ = self.sampleZsWatson(kappaJ)
        else:
            print("Only the Watson distribution has been implemented.")
        if (distributionF == "Watson"):
            self.ZsF = self.sampleZsWatson(kappaF)
        else:
            print("Only the Watson distribution has been implemented.")

        # This function only works correctly if 'Xfs' is shared among the jets and filaments.
        self.Xfs         = np.random.uniform(-1, 1, self.numberOfSamples)
        Zfs              = np.sqrt(1 - np.square(self.Xfs))

        self.PhisJ       = np.random.uniform(0, 2 * np.pi, self.numberOfSamples)
        self.PhisF       = np.random.uniform(0, 2 * np.pi, self.numberOfSamples)
        XsJ              = np.sqrt(1 - np.square(self.ZsJ))
        XsF              = np.sqrt(1 - np.square(self.ZsF))
        tanPAsJ          = XsJ * np.sin(self.PhisJ) / (self.ZsJ * Zfs - XsJ * self.Xfs * np.cos(self.PhisJ))
        tanPAsF          = XsF * np.sin(self.PhisF) / (self.ZsF * Zfs - XsF * self.Xfs * np.cos(self.PhisF))
        self.PAsJ        = np.degrees(np.arctan(tanPAsJ))
        self.PAsF        = np.degrees(np.arctan(tanPAsF))
        self.PAsDeltaAbs = np.abs(self.PAsJ - self.PAsF)
        self.PAsDeltaAbs = np.minimum(self.PAsDeltaAbs, 180 - self.PAsDeltaAbs)
        return self.PAsDeltaAbs
