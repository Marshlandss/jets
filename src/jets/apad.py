"""
Martijn Oei & Ruby Yao, September 12026
"""
# Imports: third-party
import numpy as np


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
