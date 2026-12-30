"""
Martijn Oei & Ruby Yao, September 12026
"""
# Imports: third-party
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import CubicSpline
# Imports: first-party
from jets.filament_orientation import loadFilamentAxes
from jets.jet_utils import loadPositionAnglesJet
from jets.watson import polynomialLegendreMean, sampleZsWatson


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


def calculatePositionAnglesModel(Zs, azimuths, XsFilamentTrue):
    """
    Return position angles in the forward model of the APADs (Eqs. 7 and 8 of the paper, Fig. 9).

    A unit vector starts as [X, 0, Z], with X = sqrt(1 - Z^2) >= 0, in the frame in which the true filament axis is the
    z-axis. Rotating about the y-axis takes the true filament axis to [X_f,r, 0, Z_f,r], with Z_f,r = sqrt(1 - X_f,r^2) > 0;
    rotating about the true filament axis by the azimuth then gives the vector. The observer looks along -x, so that the
    (y, z)-plane is the sky, with north along z; the true filament axis has position angle 0.

    Parameters
    ----------
    Zs             : array of shape (n,); cosines of the angles between the vectors and the true filament axis, in 1
    azimuths       : array of shape (n,); about the true filament axis, in rad
    XsFilamentTrue : array of shape (n,); X_f,r, in 1, in [-1, 1]

    Returns
    -------
    array of shape (n,); position angles, in deg, in [-90, 90]
    """
    Xs             = np.sqrt(np.clip(1 - np.square(Zs), 0, None)) # in 1
    ZsFilamentTrue = np.sqrt(1 - np.square(XsFilamentTrue))       # in 1
    with np.errstate(divide = "ignore"):
        return np.degrees(np.arctan(Xs * np.sin(azimuths) / (Zs * ZsFilamentTrue - Xs * XsFilamentTrue * np.cos(azimuths))))


def drawVariablesModel(anglesErrorFilament, RNG, numberOfSamples):
    """
    Draw the random variables of the forward model of the APADs (Sect. 3.5.1 of the paper) that do not depend on the jet
    concentration kappa_j: the jets' quantiles of Z_j and azimuths Phi_j, the true filament axes' X_f,r, and the measured
    filament position angles phi_f (Eq. 8). Reusing them for every kappa_j (common random numbers) makes the model APADs,
    and the likelihood, change smoothly with kappa_j.

    Parameters
    ----------
    anglesErrorFilament : array of shape (m,); filament orientation errors (angles between the measured and true filament
                          axes), in deg, in [0, 90]; resampled with replacement. A single 0 means no error.
    RNG                 : numpy random number generator
    numberOfSamples     : int; number of Monte Carlo samples

    Returns
    -------
    dict of arrays of shape ('numberOfSamples',): "quantilesJet" (in 1), "azimuthsJet" (Phi_j, in rad),
    "XsFilamentTrue" (X_f,r, in 1) and "positionAnglesFilament" (phi_f, in deg)
    """
    XsFilamentTrue         = RNG.uniform(-1, 1, size = numberOfSamples)                                  # in 1
    ZsFilament             = np.cos(np.radians(RNG.choice(anglesErrorFilament, size = numberOfSamples))) # in 1; Z_f
    azimuthsFilament       = RNG.uniform(0, 2 * np.pi, size = numberOfSamples)                           # in rad; Phi_f
    positionAnglesFilament = calculatePositionAnglesModel(ZsFilament, azimuthsFilament, XsFilamentTrue)  # in deg
    return {"quantilesJet"           : RNG.uniform(size = numberOfSamples),
            "azimuthsJet"            : RNG.uniform(0, 2 * np.pi, size = numberOfSamples),
            "XsFilamentTrue"         : XsFilamentTrue,
            "positionAnglesFilament" : positionAnglesFilament}


def sampleAPADsModel(kappaJet, variables):
    """
    Sample APADs (Eq. 9 of the paper) for jet axes that follow a Watson distribution of concentration 'kappaJet' about
    isotropically distributed true filament axes, with measured filament axes as drawn in 'variables'.

    Parameters
    ----------
    kappaJet  : float; concentration of the jet axes about the true filament axes, in 1
    variables : dict; as returned by 'drawVariablesModel'

    Returns
    -------
    array of shape ('numberOfSamples',); APADs, in deg, in [0, 90]
    """
    ZsJet             = sampleZsWatson(kappaJet, variables["quantilesJet"])                                        # in 1
    positionAnglesJet = calculatePositionAnglesModel(ZsJet, variables["azimuthsJet"], variables["XsFilamentTrue"]) # in deg; Eq. 7
    return calculateAPADs(positionAnglesJet, variables["positionAnglesFilament"])


def calculateCoefficientsFourier(APADs, numberOfTerms):
    """
    Return the Fourier coefficients c_n = <cos 2n APAD>, n = 1, ..., 'numberOfTerms', of a sample of APADs. The APAD
    probability density on [0, 90] deg is (1 + 2 sum_n c_n cos 2n APAD) / 90, in deg^-1. For uniformly distributed APADs,
    all c_n vanish; V = -sqrt(2N) c_1.

    Parameters
    ----------
    APADs         : array of shape (n,); in deg
    numberOfTerms : int

    Returns
    -------
    array of shape ('numberOfTerms',); in 1
    """
    return np.array([np.mean(np.cos(np.radians(2 * order * APADs))) for order in range(1, numberOfTerms + 1)])


def calculatePDsAPADs(APADs, coefficients):
    """
    Return the probability densities at 'APADs' of the APAD distributions with Fourier coefficients 'coefficients' (see
    'calculateCoefficientsFourier'), truncated after the last coefficient.

    Parameters
    ----------
    APADs        : array of shape (n,); in deg
    coefficients : array of shape (numberOfTerms,), or (k, numberOfTerms) for k distributions; in 1

    Returns
    -------
    array of shape (n,), or (n, k); in deg^-1
    """
    orders = np.arange(1, np.shape(coefficients)[-1] + 1) # in 1
    return (1 + 2 * np.cos(np.radians(2 * np.outer(APADs, orders))) @ np.transpose(coefficients)) / 90


def calculateLogLikelihoodsKappaJet(APADs, coefficientsModel):
    """
    Return the log-likelihoods of the observed 'APADs' under each model of 'coefficientsModel', with one row of Fourier
    coefficients per kappa_j. A model whose truncated density is not positive at every observed APAD gets -inf.

    Parameters
    ----------
    APADs             : array of shape (n,); in deg
    coefficientsModel : array of shape (k, numberOfTerms); in 1

    Returns
    -------
    array of shape (k,); in 1
    """
    PDs = calculatePDsAPADs(APADs, coefficientsModel) # in deg^-1
    with np.errstate(divide = "ignore", invalid = "ignore"):
        return np.where(np.all(PDs > 0, axis = 0), np.sum(np.log(PDs), axis = 0), -np.inf)


def summarizeLikelihoodKappaJet(kappasJet, logLikelihoods):
    """
    Summarize log-likelihoods of kappa_j on a grid: the maximum likelihood estimate, the 68% likelihood interval (where the
    log-likelihood lies within 1/2 of its maximum, linearly interpolated between grid points), and the signed significance
    of kappa_j != 0, sign(kappa_j,MLE) sqrt(2 [ln L_max - ln L(0)]).

    Parameters
    ----------
    kappasJet      : array of shape (k,); increasing grid of kappa_j, in 1, containing 0
    logLikelihoods : array of shape (k,); in 1

    Returns
    -------
    kappaMLE     : float; in 1
    kappaLower   : float; lower bound of the 68% interval, in 1; NaN if the interval reaches the grid's lower edge
    kappaUpper   : float; upper bound of the 68% interval, in 1; NaN if the interval reaches the grid's upper edge
    significance : float; in sigma
    """
    indexZero = int(np.argmin(np.abs(kappasJet)))
    if kappasJet[indexZero] != 0:
        raise ValueError("'kappasJet' must contain 0.")
    indexMax  = int(np.argmax(logLikelihoods))
    threshold = logLikelihoods[indexMax] - .5 # in 1
    bounds    = []
    for step in (-1, 1):
        # Walk from the maximum outwards to the last grid point inside the interval.
        index = indexMax
        while 0 <= index + step < len(kappasJet) and logLikelihoods[index + step] >= threshold:
            index += step
        if not 0 <= index + step < len(kappasJet):
            bounds.append(np.nan)
        else:
            # Interpolate linearly between the last grid point inside the interval and the first one outside.
            fraction = (logLikelihoods[index] - threshold) / (logLikelihoods[index] - logLikelihoods[index + step]) # in 1
            bounds.append(kappasJet[index] + fraction * (kappasJet[index + step] - kappasJet[index]))
    significance = np.sign(kappasJet[indexMax]) * np.sqrt(2 * (logLikelihoods[indexMax] - logLikelihoods[indexZero])) # in sigma
    return kappasJet[indexMax], bounds[0], bounds[1], significance


def calculatePosteriorKappaJet(kappasJet, logLikelihoods, kappasFine, prior = "kappa"):
    """
    Return the posterior probability density of kappa_j on the grid 'kappasFine', whose range is the prior's support.
    The log-likelihoods tabulated on 'kappasJet' are interpolated by a cubic spline and multiplied by a prior that is flat
    in kappa_j ("kappa") or flat in the jets' mean <P_2(cos theta)> about the true filament axis ("P2"). For the latter,
    the prior density in kappa_j is d<P_2>/d kappa_j, which vanishes for kappa_j -> -infinity, where <P_2> -> -1/2: the
    posterior then stays proper where the likelihood levels off.

    Parameters
    ----------
    kappasJet      : array of shape (k,); grid of the log-likelihoods, in 1
    logLikelihoods : array of shape (k,); in 1
    kappasFine     : array of shape (m,); increasing grid within the range of 'kappasJet', in 1
    prior          : str; "kappa" or "P2"

    Returns
    -------
    array of shape (m,); posterior probability density, normalized over 'kappasFine', in 1
    """
    logLikelihoodsFine = CubicSpline(kappasJet, logLikelihoods)(kappasFine)      # in 1
    densities          = np.exp(logLikelihoodsFine - np.max(logLikelihoodsFine)) # in 1
    if prior == "P2":
        polynomialsLegendreMean = [polynomialLegendreMean(kappaJet, 2) for kappaJet in kappasJet] # in 1
        densities              *= CubicSpline(kappasJet, polynomialsLegendreMean)(kappasFine, 1)  # in 1; d<P_2>/d kappa_j
    elif prior != "kappa":
        raise ValueError(f"Unknown prior '{prior}'; choose \"kappa\" or \"P2\".")
    return densities / trapezoid(densities, kappasFine)


def calculateQuantilesPosterior(kappasFine, densities, probabilities):
    """
    Return the quantiles of a posterior probability density tabulated on a fine grid, from its cumulative distribution
    (trapezoidal rule, linearly interpolated).

    Parameters
    ----------
    kappasFine    : array of shape (m,); increasing grid, in 1
    densities     : array of shape (m,); probability density on 'kappasFine', in 1
    probabilities : sequence; cumulative probabilities, in [0, 1]

    Returns
    -------
    array of shape (len('probabilities'),); in 1
    """
    distributionCumulative = cumulative_trapezoid(densities, kappasFine, initial = 0) # in 1
    return np.interp(probabilities, distributionCumulative / distributionCumulative[-1], kappasFine)
