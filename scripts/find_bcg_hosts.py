"""
Find the jet systems whose host galaxy is the brightest cluster galaxy (BCG) of a galaxy cluster of Wen & Han (12024), and
add three columns to each sample's mean cube catalogue: 'is_bcg', 'separation_cluster (arcsec)' (to the nearest cluster
position, of any mass) and 'mass_500_cluster (10^14 Msun)' (the M500 of that cluster).

A host is a BCG if its nearest cluster position lies within 'BCG_SEPARATION_MAX' and that cluster's M500 exceeds
'CLUSTER_MASS_500_MIN'. The other two columns allow either choice to be revisited without rerunning this script.
"""
# Imports: third-party
import numpy as np
import pandas as pd
# Imports: first-party
from jets.clusters import findBCGHosts, loadClustersWenHan
from jets.config import BCG_SEPARATION_MAX, CLUSTER_MASS_500_MIN, NAME_CATALOGUE_CLUSTERS
from jets.paths import DIR_INPUT, DIR_OUTPUT

# Initialize settings.
labelsSample = ("Mpc", "kpc")

# Load the clusters.
rightAscensionsCluster, declinationsCluster, _, _, _, masses500Cluster = loadClustersWenHan(DIR_INPUT / "catalogues" / NAME_CATALOGUE_CLUSTERS)
print(f"Loaded {len(masses500Cluster)} clusters, of which {np.sum(masses500Cluster > CLUSTER_MASS_500_MIN)} have M500 > {CLUSTER_MASS_500_MIN} x 10^14 Msun.")

for labelSample in labelsSample:
    pathExcel = DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_mean.xlsx"
    dataFrame = pd.read_excel(pathExcel)
    areBCGs, separations, masses500 = findBCGHosts(dataFrame["right_ascension (deg)"].to_numpy(), dataFrame["declination (deg)"].to_numpy(),
                                                   rightAscensionsCluster, declinationsCluster, masses500Cluster,
                                                   BCG_SEPARATION_MAX, CLUSTER_MASS_500_MIN)

    dataFrame["is_bcg"]                        = areBCGs
    dataFrame["separation_cluster (arcsec)"]   = separations # in arcsec
    dataFrame["mass_500_cluster (10^14 Msun)"] = masses500   # in 10^14 Msun
    dataFrame.to_excel(pathExcel, index = False)
    print(f"{labelSample}: {np.sum(areBCGs)} of {len(areBCGs)} hosts are BCGs; saved to '{pathExcel.name}'.")
