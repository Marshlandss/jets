"""
Plot histograms of the absolute position angle differences (APADs) between the jets and the Cosmic Web filaments of each
jet system sample, one figure per sample, each with two panels side by side: all jet systems, and those whose host is not
a brightest cluster galaxy (BCG) of a galaxy cluster of Wen & Han (12024). The colours are those of the published figures.

The filament axes are the second-moment axes (method "s") of the BORG SDSS posterior mean density cube, projected onto the
sky at the hosts. Each panel shows the number of jet systems per bin expected for uniformly distributed APADs (dashed
line), the 1-sigma scatter of a bin count about that expectation (band), and V = -sqrt(2N) <cos 2 APAD>, the V-test
statistic (Durand & Greenwood 11958) for the doubled APADs about 2 x 90 deg. V is standard normal for uniformly distributed
APADs and positive for an excess of jets perpendicular to their filaments.
Together, the two panels span the full page width of A&A. The vertical ticks are multiples of 1, 2, 3 or 5 times a power of
ten, never 2.5 (no 125 or 175), and the upper vertical limit is the lowest tick that leaves at least 'fractionHeadroom' of
headroom above the tallest bar or band, for the notes.
"""
# Imports: third-party
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# Imports: first-party
from jets.apad import calculateAPADs, convertCartesianToPositionAngles
from jets.filament_orientation import loadFilamentAxes
from jets.jet_utils import loadPositionAnglesJet
from jets.paths import DIR_OUTPUT


plt.rcParams.update({
    "font.family":      "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size":        9,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "pdf.fonttype":     42})

# Initialize settings.
labelsSample     = ("Mpc", "kpc")
labelMethod      = "s"                             # filament orientation estimator
binEdges         = np.linspace(0, 90, num = 6 + 1) # in deg
widthFigure      = 180 / 25.4                      # in inches; full page width of A&A
heightFigure     = 2.4                             # in inches
fontSizeNote     = 8                               # in pt
coloursFill      = {"Mpc" : "#FFDD9F",    "kpc" : "thistle"}
coloursEdge      = {"Mpc" : "darkorange", "kpc" : "mediumpurple"}
colourUniform    = "lightgray"
colourBand       = "0.2"
alphaBand        = .07                             # in 1
colourText       = "#6B6B6B"
fractionHeadroom = 1.2                             # in 1; least upper vertical limit relative to the tallest bar or band, leaving room for the notes
stepsTick        = [1, 2, 3, 5, 10]                # in 1; allowed vertical tick spacings, times a power of ten
numberOfBins     = len(binEdges) - 1               # in 1
fractionPerBin   = 1 / numberOfBins                # in 1; for uniformly distributed APADs

# Initialize paths.
pathCatalogueJet = DIR_OUTPUT / "catalogues" / "summary_catalogue15.fits" # provisional source of jet position angles; lists both samples


for labelSample in labelsSample:
    pathCatalogueFilament = DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_mean.xlsx"
    pathFigure            = DIR_OUTPUT / f"plot_apads_{labelSample}_{labelMethod}.pdf"

    # Calculate the APADs.
    catalogue              = pd.read_excel(pathCatalogueFilament)
    rightAscensions        = catalogue["right_ascension (deg)"].to_numpy() # in deg
    declinations           = catalogue["declination (deg)"].to_numpy()     # in deg
    axes                   = loadFilamentAxes(pathCatalogueFilament, labelMethod)
    positionAnglesJet      = loadPositionAnglesJet(pathCatalogueJet, rightAscensions, declinations) # in deg
    positionAnglesFilament = convertCartesianToPositionAngles(axes, rightAscensions, declinations)  # in deg
    APADs                  = calculateAPADs(positionAnglesJet, positionAnglesFilament)              # in deg

    # BCG hosts are those of galaxy clusters of Wen & Han (12024), as flagged by 'find_bcg_hosts.py'.
    areBCGs = catalogue["is_bcg"].to_numpy(dtype = bool)
    subsets = {"" : np.ones_like(areBCGs), ": excl. BCGs" : ~areBCGs} # label suffix : jet systems included

    # Plot one panel per subset.
    fig, panels = plt.subplots(1, 2, figsize = (widthFigure, heightFigure), sharey = True, layout = "constrained")
    heightMax = 0 # in 1
    for panel, (labelSubset, areIncluded) in zip(panels, subsets.items()):
        APADsSubset        = APADs[areIncluded]                                                               # in deg
        numberOfJetSystems = len(APADsSubset)                                                                 # in 1
        counts, _          = np.histogram(APADsSubset, bins = binEdges)                                       # in 1
        countExpected      = numberOfJetSystems * fractionPerBin                                              # in 1
        countSD            = np.sqrt(numberOfJetSystems * fractionPerBin * (1 - fractionPerBin))              # in 1; binomial
        scoreV             = -np.sqrt(2 * numberOfJetSystems) * np.mean(np.cos(np.radians(2 * APADsSubset))) # in 1
        heightMax          = max(heightMax, np.max(counts), countExpected + countSD)                          # in 1
        print(f"{labelSample}{labelSubset}: N = {numberOfJetSystems}, counts = {counts.tolist()}, expected = {countExpected:.1f} "
              f"+- {countSD:.1f}, V = {scoreV:.2f}")

        panel.bar(binEdges[ : -1], counts, width = np.diff(binEdges), align = "edge", color = coloursFill[labelSample],
                  edgecolor = coloursEdge[labelSample], linewidth = 1, zorder = 2)
        panel.axhspan(countExpected - countSD, countExpected + countSD, color = colourBand, alpha = alphaBand, linewidth = 0, zorder = 3)
        panel.axhline(countExpected, color = colourUniform, linestyle = "--", linewidth = 1, zorder = 4)
        textLabel = panel.text(.025, .95, rf"$\mathbf{{{labelSample}}}$-$\mathbf{{scale}}${labelSubset}", transform = panel.transAxes,
                               ha = "left", va = "top", color = colourText)
        panel.annotate(rf"$N = {numberOfJetSystems}$, $V = {scoreV:.2f}$", xy = (0, 0), xycoords = textLabel, xytext = (0, -2),
                       textcoords = "offset points", ha = "left", va = "top", fontsize = fontSizeNote, color = colourText)
        panel.set_xlim(binEdges[0], binEdges[-1])
        panel.set_xticks(binEdges)

    # Set the upper vertical limit to the lowest tick that leaves enough headroom.
    panels[0].yaxis.set_major_locator(MaxNLocator(nbins = "auto", steps = stepsTick))
    ticks = panels[0].yaxis.get_major_locator().tick_values(0, fractionHeadroom * heightMax) # in 1
    panels[0].set_ylim(0, np.min(ticks[ticks >= fractionHeadroom * heightMax]))
    panels[0].set_ylabel("№ jet systems")
    fig.supxlabel(r"jet–filament PA difference $|\Delta\phi_\mathrm{jf}|$ (°)", fontsize = plt.rcParams["axes.labelsize"])
    fig.savefig(pathFigure)
    plt.close(fig)
    print(f"Saved '{pathFigure}'.")
