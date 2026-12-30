"""
Plot what the APADs say about the jet Watson concentration kappa_j, for each jet system sample (one panel each) and each
filament orientation error budget fitted by 'fit_kappa_jet.py' (one line each), in two figures of two panels:
    1. the likelihood, relative to its maximum; for a prior flat in kappa_j on 'supportKappaFlat', this is also the
       posterior;
    2. the posterior for a prior flat in the jets' mean <P_2(cos theta)> about the filament axis ('calculatePosteriorKappaJet'),
       relative to its maximum.
For the budgets in 'budgetsMarked', each panel marks the maximum with a faint vertical line and a dot, and shades the area
under the curve over the 5%-95% credible interval. A vertical grey line marks kappa_j = 0 (isotropic jets). Both figures
share the kappa_j limits 'limitsKappa'. The log-likelihoods, tabulated on a grid of kappa_j, are drawn through a cubic
spline. Together, the two panels of each figure span the full page width of A&A.
"""
# Imports: third-party
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
# Imports: first-party
from jets.apad import calculatePosteriorKappaJet, calculateQuantilesPosterior
from jets.config import FILAMENT_ERROR_UNMODELLED_MEDIAN
from jets.paths import DIR_OUTPUT


def plotPanels(prior, supportKappa, labelAxisY, pathFigure):
    """
    Draw one figure: per sample, the posterior of kappa_j for 'prior' ("kappa" or "P2") on 'supportKappa', relative to its
    maximum, for each fitted budget; for the budget in 'budgetsMarked', also its maximum and 5%-95% credible interval.
    Print the maximum and the credible interval of every curve.
    """
    fig, panels = plt.subplots(1, 2, figsize = (widthFigure, heightFigure), sharey = True, layout = "constrained")
    for panel, labelSample in zip(panels, labelsSample):
        logLikelihoods = np.load(DIR_OUTPUT / f"kappa_jet_log_likelihoods_{labelSample}_{labelMethod}.npz")
        kappasFine     = np.linspace(*supportKappa, num = int(round((supportKappa[1] - supportKappa[0]) / stepKappaFine)) + 1) # in 1
        panel.axvline(0, color = colourReference, linewidth = 1, zorder = 1)
        for labelBudget in labelsBudget:
            if labelBudget not in logLikelihoods.files:
                continue
            densities           = calculatePosteriorKappaJet(logLikelihoods["kappasJet"], logLikelihoods[labelBudget], kappasFine, prior) # in 1
            kappaMax            = kappasFine[np.argmax(densities)]                                                                   # in 1
            kappaLow, kappaHigh = calculateQuantilesPosterior(kappasFine, densities, probabilitiesInterval)                          # in 1
            print(f"{labelSample}, {labelBudget}, prior flat in {prior} on [{supportKappa[0]}, {supportKappa[1]}]: maximum at kappa_j = "
                  f"{kappaMax:+.2f}; {100 * probabilitiesInterval[0]:.0f}%-{100 * probabilitiesInterval[1]:.0f}%: {kappaLow:+.2f} to {kappaHigh:+.2f}")

            panel.plot(kappasFine, densities / np.max(densities), color = coloursSample[labelSample], linestyle = stylesBudget[labelBudget],
                       linewidth = 1.5, zorder = 3)
            if labelBudget in budgetsMarked:
                isInterval = (kappasFine >= kappaLow) & (kappasFine <= kappaHigh)
                panel.fill_between(kappasFine[isInterval], densities[isInterval] / np.max(densities), color = coloursSample[labelSample],
                                   alpha = alphaInterval, linewidth = 0, zorder = 0)
                panel.axvline(kappaMax, color = coloursSample[labelSample], alpha = alphaMaximum, linewidth = 1, zorder = 2)
                panel.plot(kappaMax, 1, marker = "o", markersize = 4, color = coloursSample[labelSample], zorder = 4)
        panel.text(.025, .95, rf"$\mathbf{{{labelSample}}}$-$\mathbf{{scale}}$", transform = panel.transAxes, ha = "left", va = "top",
                   color = colourText)
        panel.set_xlim(*limitsKappa[labelSample])
        panel.set_ylim(0, 1.08)
        panel.set_xlabel(r"jet Watson concentration $\kappa_\mathrm{j}$")
    panels[0].set_ylabel(labelAxisY)

    # Key the budgets once, below both panels, in a neutral colour.
    handles = [Line2D([], [], color = "0.25", linestyle = stylesBudget[labelBudget], linewidth = 1.5, label = label)
               for labelBudget, label in labelsBudget.items()]
    fig.legend(handles = handles, loc = "outside lower center", ncols = len(handles))
    fig.savefig(pathFigure)
    plt.close(fig)
    print(f"Saved '{pathFigure}'.")


plt.rcParams.update({
    "font.family":      "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size":        9,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "legend.frameon":   False,
    "pdf.fonttype":     42})

# Initialize settings.
labelsSample          = ("Mpc", "kpc")
labelMethod           = "s"                                                         # filament orientation estimator
labelsBudget          = {"B0" : "no filament orientation error",
                         "B1" : "localization, posterior, and voxelization errors",
                         "B2" : f"additional {FILAMENT_ERROR_UNMODELLED_MEDIAN:.0f}° systematic error"} # budgets drawn, if fitted
stylesBudget          = {"B0" : "--", "B1" : "-", "B2" : ":"}
budgetsMarked         = ("B1",)                                                     # budgets whose maximum and credible interval are drawn
coloursSample         = {"Mpc" : "darkorange", "kpc" : "mediumpurple"}              # as in the APAD figures
supportKappaFlat      = (-10, 10)                                                   # in 1; of the prior flat in kappa_j
supportKappaP2        = (-20, 10)                                                   # in 1; of the prior flat in <P_2>: the whole fitted grid
limitsKappa           = {"Mpc" : (-10, 2), "kpc" : (-2.5, 1)}                       # in 1; of both figures
probabilitiesInterval = (.05, .95)                                                  # in 1; of the credible interval
stepKappaFine         = 1e-3                                                        # in 1; of the spline evaluation
alphaInterval         = .12                                                         # in 1
alphaMaximum          = .5                                                          # in 1
widthFigure           = 180 / 25.4                                                  # in inches; full page width of A&A
heightFigure          = 2.4                                                         # in inches
colourReference       = "0.6"
colourText            = "#6B6B6B"

plotPanels("kappa", supportKappaFlat, r"likelihood $\mathcal{L}\,/\,\mathcal{L}_\mathrm{max}$",
           DIR_OUTPUT / f"plot_kappa_jet_likelihoods_{labelMethod}.pdf")
plotPanels("P2",    supportKappaP2,   r"posterior $p\,/\,p_\mathrm{max}$",
           DIR_OUTPUT / f"plot_kappa_jet_posteriors_flat_P2_{labelMethod}.pdf")
