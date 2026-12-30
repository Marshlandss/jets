"""
Test the null hypothesis that the absolute position angle differences (APADs) between jets and Cosmic Web filaments are
uniformly distributed on [0, 90] deg, for each jet system sample, with and without the jet systems whose host is a
brightest cluster galaxy (BCG). Four tests: the V-test (one-sided), Kolmogorov--Smirnov, Cramer--von Mises, and the binomial
test of the number of APADs above 45 deg (see 'testUniformityAPADs').

The filament axes are the second-moment axes (method "s") of the BORG SDSS posterior mean density cube. Prints the table
(p-values in %, as in Table 1 of the paper) and saves it, with N and V, to 'DIR_OUTPUT'.
"""
# Imports: third-party
import pandas as pd
# Imports: first-party
from jets.apad import calculateScoreV, loadAPADs, testUniformityAPADs
from jets.paths import DIR_OUTPUT

# Initialize settings.
labelsSample = ("Mpc", "kpc")
labelMethod  = "s" # filament orientation estimator

# Initialize paths.
pathCatalogueJet = DIR_OUTPUT / "catalogues" / "summary_catalogue15.fits" # provisional source of jet position angles; lists both samples
pathTable        = DIR_OUTPUT / f"apad_uniformity_{labelMethod}.csv"

# Run the tests for each sample, with and without BCG hosts.
columns = {}
for labelSample in labelsSample:
    APADs, areBCGs = loadAPADs(DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_mean.xlsx", pathCatalogueJet, labelMethod)
    for labelSubset, APADsSubset in (("", APADs), (", excl. BCGs", APADs[~areBCGs])):
        columns[f"{labelSample}-scale{labelSubset}"] = {"N" : len(APADsSubset), "V" : calculateScoreV(APADsSubset),
                                                        **testUniformityAPADs(APADsSubset)}
table = pd.DataFrame(columns)

# Report the p-values in %, as in the paper, and save the table.
namesTest    = [name for name in table.index if name not in ("N", "V")]
tablePrinted = pd.DataFrame({column : [f"{values['N']:d}", f"{values['V']:.2f}", *[f"{100 * values[name]:.1f}%" for name in namesTest]]
                             for column, values in columns.items()}, index = ["N", "V", *namesTest])
print(tablePrinted.to_string())
table.to_csv(pathTable)
print(f"Saved '{pathTable}'.")
