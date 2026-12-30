"""
Fit the concentration kappa_j of the Watson distribution of jet axes about their true filament axes to the observed
APADs, for each jet system sample and filament orientation error budget, by maximum likelihood on a grid of kappa_j.

The forward model is that of Sect. 3.5.1 of the paper (Eqs. 7-9): the true filament axes are isotropic, the jet axes
follow the Watson distribution about them, and the measured filament axes deviate from the true ones by errors drawn
from the budget. For each kappa_j, the model APAD density is a Fourier series whose coefficients are estimated from
'APAD_NUMBER_OF_SAMPLES' Monte Carlo samples, with the same random numbers for every kappa_j (see 'drawVariablesModel').
Each sample and budget has its own random number generator, seeded from 'SEED' and their labels, so that its result does
not depend on which other samples and budgets are fitted.
Budget B0 is no filament orientation error; B1-B3 are read from the files of 'find_filament_orientation_errors_total.py',
and skipped when missing. Saves the log-likelihoods per sample to 'DIR_OUTPUT' and prints, per budget, the maximum
likelihood estimate, the 68% likelihood interval, and the significance of kappa_j != 0.
"""
# Imports: third-party
import numpy as np
# Imports: first-party
from jets.apad import (calculateCoefficientsFourier, calculateLogLikelihoodsKappaJet, drawVariablesModel, loadAPADs,
                       sampleAPADsModel, summarizeLikelihoodKappaJet)
from jets.config import APAD_NUMBER_OF_SAMPLES, APAD_NUMBER_OF_TERMS, SEED
from jets.paths import DIR_OUTPUT

# Initialize settings.
labelsSample = ("Mpc", "kpc")
labelMethod  = "s"                                 # filament orientation estimator
labelsBudget = ("B0", "B1", "B2", "B3")            # filament orientation error budgets
kappasJet    = np.linspace(-20, 10, num = 300 + 1) # in 1; contains 0

# Initialize paths.
pathCatalogueJet = DIR_OUTPUT / "catalogues" / "summary_catalogue15.fits" # provisional source of jet position angles; lists both samples

for labelSample in labelsSample:
    APADs, _       = loadAPADs(DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_mean.xlsx", pathCatalogueJet, labelMethod) # in deg
    logLikelihoods = {}
    for labelBudget in labelsBudget:
        pathErrors = DIR_OUTPUT / f"filament_orientation_errors_total_{labelBudget}_{labelSample}_{labelMethod}.npy"
        if labelBudget == "B0":
            anglesErrorFilament = np.zeros(1) # in deg
        elif pathErrors.exists():
            anglesErrorFilament = np.load(pathErrors) # in deg
        else:
            print(f"{labelSample}, {labelBudget}: skipped, as '{pathErrors.name}' does not exist.")
            continue

        # Tabulate the model's Fourier coefficients on the grid, and evaluate the likelihood of the observed APADs.
        RNG                         = np.random.default_rng([SEED, *f"{labelSample} {labelBudget}".encode()])
        variables                   = drawVariablesModel(anglesErrorFilament, RNG, APAD_NUMBER_OF_SAMPLES)
        coefficientsModel           = np.array([calculateCoefficientsFourier(sampleAPADsModel(kappaJet, variables), APAD_NUMBER_OF_TERMS)
                                                for kappaJet in kappasJet]) # in 1
        logLikelihoods[labelBudget] = calculateLogLikelihoodsKappaJet(APADs, coefficientsModel) # in 1
        kappaMLE, kappaLower, kappaUpper, significance = summarizeLikelihoodKappaJet(kappasJet, logLikelihoods[labelBudget])
        print(f"{labelSample}, {labelBudget} (N = {len(APADs)}): kappa_j = {kappaMLE:+.2f} (68%: {kappaLower:+.2f} to {kappaUpper:+.2f}); "
              f"{significance:+.2f} sigma from kappa_j = 0")

    pathLogLikelihoods = DIR_OUTPUT / f"kappa_jet_log_likelihoods_{labelSample}_{labelMethod}.npz"
    np.savez(pathLogLikelihoods, kappasJet = kappasJet, **logLikelihoods)
    print(f"Saved '{pathLogLikelihoods}'.")
