"""
Draw, for each jet system sample and each filament orientation error budget in 'labelsBudget', the Watson distribution of
the sample's jet axes about the filament axis, at the maximum-likelihood jet Watson concentration kappa_j (fitted by
'fit_kappa_jet.py'), as a probability density on the unit sphere; one figure per sample and budget. The filament axis runs
through the poles; the equator holds the jet axes perpendicular to it. The density is shown relative to an isotropic
distribution, 1 / (4 pi), on a diverging colour scale with the same range for all samples: white at isotropy, the sample's
colour above it, and a colour as light but of another hue below it. Lines of latitude are drawn every 15 deg (the equator
heavier); those in 'latitudesLabelled' are labelled beyond the sphere's outline, at the end of a tick that runs outward
along the radius from the line's rightmost visible point. The sphere is seen orthographically from 'elevation' above the
equatorial plane, and is opaque: the hidden parts of the lines are left out.
kappa_j is found as in 'plot_kappa_jet_likelihoods.py': the maximum of the cubic spline through the log-likelihoods.
Each figure spans one column of A&A.
"""
# Imports: third-party
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import hyp1f1
# Imports: first-party
from jets.apad import calculatePosteriorKappaJet
from jets.paths import DIR_OUTPUT


def projectOrthographically(xs, ys, zs):
    """
    Project points (x, y, z), with z along the filament axis, for a viewer at 'elevation' above the equatorial plane.
    Return the horizontal and vertical screen coordinates and the depth (positive towards the viewer).
    """
    return xs, ys * np.sin(elevation) + zs * np.cos(elevation), -ys * np.cos(elevation) + zs * np.sin(elevation)


plt.rcParams.update({
    "font.family":      "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size":        9,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "pdf.fonttype":     42})

# Initialize settings.
labelsSample      = ("Mpc", "kpc")
labelMethod       = "s"                                 # filament orientation estimator
labelsBudget      = ("B1", "B2")                        # B1: localization, posterior, and voxelization errors; B2: these and an assumed systematic error
stepKappaFine     = 1e-3                                # in 1; of the spline evaluation
elevation         = np.radians(30)                      # in rad; of the viewing direction
latitudes         = np.radians(np.arange(-75, 76, 15))  # in rad
latitudesLabelled = np.radians(np.arange(-30, 61, 30))  # in rad; each must be visible: from 30 deg, the -60 deg line lies behind the sphere
lengthAxis        = 1.5                                 # in 1; of each half of the filament axis drawn, in sphere radii
lengthTicks       = .04                                 # in 1; of the latitude ticks, in sphere radii
limitsDensity     = (0, 2)                              # in 1; relative to isotropy
numberOfPixels    = 1600                                # across the sphere
coloursSample     = {"Mpc" : "darkorange", "kpc" : "mediumpurple"} # as in the APAD figures; for densities above isotropy
coloursDeficit    = {"Mpc" : "#78B0E0",    "kpc" : "#4C9460"}      # as light as the sample colours (CIELAB L* = 70 and 55); for densities below
colourLines       = "0.3"
colourOutline     = "0.25"
colourAxis        = "0.15"
colourText        = "#6B6B6B"
widthFigure       = 4.02                                # in inches; before cropping to one column of A&A
heightFigure      = 3.19                                # in inches; before cropping

# Invert the projection for the visible hemisphere, pixel by pixel, with depth sqrt(1 - u^2 - w^2).
coordinates = np.linspace(-1, 1, numberOfPixels)                                 # in 1
us, ws      = np.meshgrid(coordinates, coordinates)
radii       = np.hypot(us, ws)                                                   # in 1
zs          = ws * np.cos(elevation) + np.sqrt(np.clip(1 - radii ** 2, 0, None)) * np.sin(elevation) # in 1; cosine of the angle to the filament axis
opacities   = np.clip((1 - radii) * (numberOfPixels - 1) / 2 + .5, 0, 1)        # in 1; zero beyond the outline, which is anti-aliased

norm          = Normalize(*limitsDensity)
longitudes    = np.linspace(0, 2 * np.pi, 1441) # in rad
anglesOutline = np.linspace(0, 2 * np.pi, 721)  # in rad

for labelSample in labelsSample:
    logLikelihoods = np.load(DIR_OUTPUT / f"kappa_jet_log_likelihoods_{labelSample}_{labelMethod}.npz")
    kappasJet      = logLikelihoods["kappasJet"]                                                                     # in 1
    kappasFine     = np.linspace(kappasJet[0], kappasJet[-1], num = int(round((kappasJet[-1] - kappasJet[0]) / stepKappaFine)) + 1) # in 1
    colourmap      = LinearSegmentedColormap.from_list("isotropy", [coloursDeficit[labelSample], "white", coloursSample[labelSample]])

    for labelBudget in labelsBudget:
        # Find the maximum-likelihood kappa_j.
        likelihoods   = calculatePosteriorKappaJet(kappasJet, logLikelihoods[labelBudget], kappasFine) # in 1; prior flat in kappa_j
        kappaJet      = kappasFine[np.argmax(likelihoods)]                                            # in 1
        normalization = hyp1f1(.5, 1.5, kappaJet)                                                     # in 1; the density is exp(kappa_j z^2) / normalization / (4 pi)
        print(f"{labelSample}, {labelBudget}: maximum-likelihood kappa_j = {kappaJet:+.3f}; density relative to isotropy "
              f"{np.exp(kappaJet) / normalization:.3f} at the poles and {1 / normalization:.3f} at the equator")

        colours         = colourmap(norm(np.exp(kappaJet * zs ** 2) / normalization))
        colours[..., 3] = opacities

        fig, panel = plt.subplots(figsize = (widthFigure, heightFigure), layout = "constrained")
        panel.imshow(colours, extent = (-1, 1, -1, 1), origin = "lower", interpolation = "none", zorder = 1)

        for latitude in latitudes:
            usLatitude, wsLatitude, depths = projectOrthographically(np.cos(latitude) * np.cos(longitudes), np.cos(latitude) * np.sin(longitudes),
                                                                     np.full_like(longitudes, np.sin(latitude)))
            panel.plot(usLatitude, np.where(depths >= 0, wsLatitude, np.nan), color = colourLines, linewidth = .9 if np.isclose(latitude, 0) else .45,
                       alpha = .85, zorder = 2)
        panel.plot(np.cos(anglesOutline), np.sin(anglesOutline), color = colourOutline, linewidth = .8, zorder = 3)

        # Label lines of latitude beyond the outline, with a tick along the radius from each line's rightmost visible point.
        for latitude in latitudesLabelled:
            usLatitude, wsLatitude, depths = projectOrthographically(np.cos(latitude) * np.cos(longitudes), np.cos(latitude) * np.sin(longitudes),
                                                                     np.full_like(longitudes, np.sin(latitude)))
            indexRightmost = np.argmax(np.where(depths >= 0, usLatitude, -np.inf))
            angleTick      = np.arctan2(wsLatitude[indexRightmost], usLatitude[indexRightmost])                            # in rad
            radiiTick      = np.array([np.hypot(usLatitude[indexRightmost], wsLatitude[indexRightmost]), 1 + lengthTicks]) # in 1
            panel.plot(radiiTick * np.cos(angleTick), radiiTick * np.sin(angleTick), color = colourText, linewidth = .6, zorder = 3)
            panel.text((1 + 1.5 * lengthTicks) * np.cos(angleTick), (1 + 1.5 * lengthTicks) * np.sin(angleTick), rf"${np.degrees(latitude):.0f}^\circ$",
                       ha = "left", va = "center", fontsize = 8, color = colourText)

        # Draw the filament axis where the opaque sphere does not hide it: above the north pole, and below the outline in the south.
        panel.plot([0, 0], [np.cos(elevation), lengthAxis * np.cos(elevation)], color = colourAxis, linewidth = 1.2, solid_capstyle = "butt", zorder = 3)
        panel.plot([0, 0], [-1, -lengthAxis * np.cos(elevation)], color = colourAxis, linewidth = 1.2, solid_capstyle = "butt", zorder = 3)
        panel.plot(0, np.cos(elevation), marker = "o", markersize = 2.5, color = colourAxis, zorder = 4)
        panel.text(.07, lengthAxis * np.cos(elevation), "filament axis", ha = "left", va = "top", fontsize = 8)

        panel.text(-1.1, 1.3, rf"$\mathbf{{{labelSample}}}$-$\mathbf{{scale}}$", ha = "left", va = "top", color = colourText)
        panel.text(-1.1, 1.13, rf"$\kappa_\mathrm{{j}} = {kappaJet:.1f}$", ha = "left", va = "top", fontsize = 8)
        panel.set_xlim(-1.1, 1.3)
        panel.set_ylim(-lengthAxis * np.cos(elevation) - .02, lengthAxis * np.cos(elevation) + .02)
        panel.set_aspect("equal")
        panel.axis("off")

        colourbar = fig.colorbar(ScalarMappable(norm, colourmap), ax = panel, shrink = .7, aspect = 18, pad = .02, ticks = [0, .5, 1, 1.5, 2])
        colourbar.set_label("jet axis density relative to isotropy")
        colourbar.outline.set_linewidth(.6)
        colourbar.solids.set_rasterized(False)              # as vectors: a bitmap at the saving resolution need not fill the outline
        colourbar.solids.set_edgecolor("face")              # no hairline seams between the colour steps in PDF viewers

        pathFigure = DIR_OUTPUT / f"plot_watson_density_sphere_{labelSample}_{labelBudget}_{labelMethod}.pdf"
        fig.savefig(pathFigure, bbox_inches = "tight", pad_inches = .02)
        plt.close(fig)
        print(f"Saved '{pathFigure}'.")
