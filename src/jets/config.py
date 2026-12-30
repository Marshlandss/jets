# Set the jet system samples to analyse. The key is the sample label, used in output file names.
SAMPLES = {"Mpc" : {"nameCatalogue"       : "GGO_catalogue_2025_02_with3C236.fits",
                    "nameDirectoryImages" : "images",
                    "pixelShift"          : 0, # in pixels; shifts plot by indicated number of pixels to the top right
                    "namesColumn"         : {"rightAscension"   : "host_right_ascension_(deg)",
                                             "declination"      : "host_declination_(deg)",
                                             "redshift"         : "host_redshift_mean_(1)",
                                             "areSpectroscopic" : "host_redshift_spectroscopic",
                                             "lengthAngular"    : "outflow_length_angular_mean_(arcmin)"}},
           "kpc" : {"nameCatalogue"       : "agn-v1.1.fits",
                    "nameDirectoryImages" : "cleaned_fits_without_dups",
                    "pixelShift"          : 1, # in pixels
                    "namesColumn"         : {"rightAscension"   : "optRA",
                                             "declination"      : "optDec",
                                             "redshift"         : "z_best",
                                             "areSpectroscopic" : "host_redshift_spectroscopic",
                                             "lengthAngular"    : "outflow_length_angular_mean_(arcmin)"}}}

# Set random seed.
SEED = 0

# Set jet orientation search parameters.
JET_ANGLE_STEP        = 1.  # in deg; angular resolution of the jet orientation search
BEST_ANGLE_THRESHOLD  = .85 # in 1
NAN_PERCENTAGE_CUTOFF = 43. # in %

# Set cosmology and BORG SDSS parameters.
LITTLE_H                     = 0.702                                                    # in 1; H_0 / (100 km/s/Mpc), matching Jasche et al. (12015)
OMEGA_MATTER                 = 0.272                                                    # in 1; flat cosmology, matching Jasche et al. (12015)
DENSITY_MEAN_TODAY           = 2.6e-24                                                  # in g/m^3
BORG_BOX_SIZE_MPC_H          = 750.                                                     # in Mpc/h; comoving
BORG_NUMBER_OF_VOXELS        = 256                                                      # in 1; per axis
BORG_VOXEL_SIZE_MPC          = BORG_BOX_SIZE_MPC_H / (BORG_NUMBER_OF_VOXELS * LITTLE_H) # in Mpc (≈ 4.17); comoving
BORG_COORDINATES_MINIMUM     = (-700., -375., -50.)                                     # in Mpc/h; comoving equatorial (x, y, z) of the box corner; reproduces the catalogues' direct host voxels
BORG_NUMBER_OF_REALIZATIONS  = 41                                                       # in 1
BORG_INDEX_REALIZATION_START = 2000                                                     # in 1; index of the loop's first realization
BORG_INDEX_REALIZATION_STEP  = 250                                                      # in 1; index spacing between consecutive realizations

# Set voxelization error simulation parameters.
FILAMENT_NUMBER_OF_SIMULATIONS = int(1e4) # in 1
FILAMENT_TOLERANCE_REL         = 1e-3     # in 1
# Set beta-profile filament parameters from Tuominen et al. (12021).
FILAMENT_BETA                  = 2.0      # in 1
FILAMENT_DENSITY_CENTRAL       = 1.6e-23  # in g/m^3
FILAMENT_RADIUS_CORE           = 1.2      # in Mpc

# Set filament orientation search parameters.
FILAMENT_ANGLE_STEP = 1.  # in deg; angular resolution of the filament orientation search
FILAMENT_LAMBDA_MAX = 2.5 # in BORG voxel side lengths; half-length of the line segment integrated over

# Set second-moment filament orientation parameters.
FILAMENT_WIDTH_WINDOW    = 1.   # in BORG voxel side lengths; standard deviation of the Gaussian window; scale-matched to FILAMENT_LAMBDA_MAX
FILAMENT_RADIUS_CUTOUT   = 5    # in BORG voxel side lengths; covers 4.5 FILAMENT_WIDTH_WINDOW for any host position within its voxel
HOST_VELOCITY_DISPERSION = 300. # in km/s; line-of-sight peculiar velocity dispersion of host galaxies
FILAMENT_NUMBER_OF_DRAWS = 100  # in 1; peculiar velocity draws per host

# Set brightest cluster galaxy (BCG) parameters.
NAME_CATALOGUE_CLUSTERS = "clusters_wen_han_12024.dat" # in 'DIR_INPUT / "catalogues"'; table 2 of Wen & Han (12024), clusters from the DESI Legacy Imaging Surveys
CLUSTER_MASS_500_MIN    = 1.                           # in 10^14 Msun; Wen & Han (12024) list clusters down to 0.47; a higher threshold keeps jet systems in groups, as M500 follows from richness with 0.2 dex scatter
BCG_SEPARATION_MAX      = 6.                           # in arcsec; a host this close to a cluster position (that of its BCG) is that BCG

# Set filament orientation error budget parameters.
FILAMENT_ERROR_UNMODELLED_MEDIAN = 10. # in deg; assumed, as a stopgap, for the BORG SDSS data model's systematics (gravity model, galaxy bias model, redshift-space distortions); budget B2

# Set APAD forward model parameters.
APAD_NUMBER_OF_SAMPLES = int(1e6) # in 1; Monte Carlo samples per kappa_j; the Fourier coefficients then have a noise of about 7e-4
APAD_NUMBER_OF_TERMS   = 8        # in 1; Fourier terms of the model APAD probability density

# Set saving parameters.
SAVING_PLOTS    = True
# If True:  Replaces all files
# If False: Only adds missing files
#           OR if file is placed in the wrong folder, file will be removed and recreated in the correct folder
# Set False if you have already generated plots and are sorting them manually (using the manual adjustment lists)
OVERWRITE_FILES = False
SAVE_FORMAT     = "pdf"
