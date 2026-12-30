"""
Load galaxy cluster catalogues, and find the jet systems whose host galaxy is a brightest cluster galaxy (BCG).
"""
# Imports: third-party
from astropy.coordinates import SkyCoord
import pandas as pd


def loadClustersWenHan(pathCatalogue):
    """
    Load the galaxy clusters of Wen & Han (12024), identified from the DESI Legacy Imaging Surveys (their table 2; 1.58
    million clusters). Each cluster is listed at the position of its BCG.

    The file starts with a byte-by-byte description of its columns, ending in a line of dashes. That description does not
    match the rows: from 'zCl' on, the values lie 1 to 5 bytes further to the right. The rows are therefore split on
    whitespace, which the values never contain.

    Parameters
    ----------
    pathCatalogue : path to the catalogue, with its byte-by-byte description on top

    Returns
    -------
    rightAscensions  : array of shape (n,); of the BCGs, in deg
    declinations     : array of shape (n,); of the BCGs, in deg
    redshifts        : array of shape (n,); in 1; spectroscopic where 'areSpectroscopic', photometric elsewhere
    areSpectroscopic : array of shape (n,); bool
    radii500         : array of shape (n,); in Mpc
    masses500        : array of shape (n,); in 10^14 Msun; from a scaling relation with richness, with a scatter of 0.2 dex
    """
    with open(pathCatalogue) as file:
        linesHead = [next(file) for _ in range(100)]
    numberOfLinesHeader = max(index for index, line in enumerate(linesHead) if line.startswith("-" * 40)) + 1 # in 1
    indicesField        = {"RAdeg" : 2, "DEdeg" : 3, "zCl" : 4, "f_zCl" : 5, "r500" : 9, "M500" : 11}          # whitespace-separated fields, counted from 0
    dataFrame           = pd.read_csv(pathCatalogue, sep = r"\s+", header = None, skiprows = numberOfLinesHeader,
                                      usecols = list(indicesField.values()))
    return (dataFrame[indicesField["RAdeg"]].to_numpy(dtype = float), dataFrame[indicesField["DEdeg"]].to_numpy(dtype = float),
            dataFrame[indicesField["zCl"]].to_numpy(dtype = float),   dataFrame[indicesField["f_zCl"]].to_numpy(dtype = bool),
            dataFrame[indicesField["r500"]].to_numpy(dtype = float),  dataFrame[indicesField["M500"]].to_numpy(dtype = float))


def findBCGHosts(rightAscensions, declinations, rightAscensionsCluster, declinationsCluster, masses500Cluster,
                 separationMaximum, mass500Minimum):
    """
    Decide, for each host galaxy at ('rightAscensions', 'declinations'), whether it is a BCG: whether its nearest cluster
    position (that of the cluster's BCG) lies within 'separationMaximum', and that cluster's M500 exceeds 'mass500Minimum'.

    Parameters
    ----------
    rightAscensions        : array of shape (n,); of the host galaxies, in deg
    declinations           : array of shape (n,); of the host galaxies, in deg
    rightAscensionsCluster : array of shape (m,); of the clusters' BCGs, in deg
    declinationsCluster    : array of shape (m,); of the clusters' BCGs, in deg
    masses500Cluster       : array of shape (m,); in 10^14 Msun
    separationMaximum      : float; in arcsec
    mass500Minimum         : float; in 10^14 Msun

    Returns
    -------
    areBCGs     : array of shape (n,); bool
    separations : array of shape (n,); to the nearest cluster position, in arcsec
    masses500   : array of shape (n,); M500 of the nearest cluster, in 10^14 Msun
    """
    coordinates             = SkyCoord(rightAscensions, declinations, unit = "deg")
    coordinatesCluster      = SkyCoord(rightAscensionsCluster, declinationsCluster, unit = "deg")
    indices, separations, _ = coordinates.match_to_catalog_sky(coordinatesCluster)
    separations             = separations.arcsec        # in arcsec
    masses500               = masses500Cluster[indices] # in 10^14 Msun
    areBCGs                 = (separations <= separationMaximum) & (masses500 > mass500Minimum)
    return areBCGs, separations, masses500
