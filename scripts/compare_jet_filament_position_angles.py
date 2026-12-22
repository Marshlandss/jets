"""
"""
# Imports: third-party
import math
import os
import ast
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# Imports: first-party
from jets.comparision_utils import find_matching_index, calculate_pa, update_sheet
from jets.paths import DIR_OUTPUT, DIR_INPUT

# Initialize settings.
labelSample                     = "Mpc"
DATA_BORG_SDSS_DENSITY          = np.load(DIR_INPUT  / "reconstructions" / "borg_sdss_density.npz")
DATA_BORG_SDSS_TWEB             = np.load(DIR_INPUT  / "reconstructions" / "borg_sdss_tweb.npz")
JET_ORIENT_EXCEL_DIR            = DIR_OUTPUT / "catalogues" / f"catalogue_jet_{labelSample}.xlsx"
FILAMENT_ORIENT_EXCEL_DIR       = DIR_OUTPUT / "catalogues" / f"catalogue_filament_{labelSample}_mean.xlsx"
JET_FILAMENT_COMPARISON_EXCEL_DIR   = DIR_OUTPUT / "catalogues" / f"catalogue_jet_filament_comparison_{labelSample}_mean.xlsx"

# Data from `DATA_BORG_SDSS_DENSITY` 
densitiesMean                   = DATA_BORG_SDSS_DENSITY["mean"] + 1 # in today's mean matter density
densitiesSD                     = DATA_BORG_SDSS_DENSITY["stdv"]     # in today's mean matter density

# Test 
# densitiesMean                 = densitiesMeanSynthetic

# Data from `DATA_BORG_SDSS_TWEB`
probabilitiesVoid               = DATA_BORG_SDSS_TWEB["voids"]       # in 1
probabilitiesSheet              = DATA_BORG_SDSS_TWEB["sheets"]      # in 1
probabilitiesFilament           = DATA_BORG_SDSS_TWEB["filaments"]   # in 1
probabilitiesCluster            = DATA_BORG_SDSS_TWEB["clusters"]    # in 1
comovingXMin                    = DATA_BORG_SDSS_TWEB["ranges"][0]   # in Mpc / h
comovingXMax                    = DATA_BORG_SDSS_TWEB["ranges"][1]   # in Mpc / h
comovingYMin                    = DATA_BORG_SDSS_TWEB["ranges"][2]   # in Mpc / h
comovingYMax                    = DATA_BORG_SDSS_TWEB["ranges"][3]   # in Mpc / h
comovingZMin                    = DATA_BORG_SDSS_TWEB["ranges"][4]   # in Mpc / h
comovingZMax                    = DATA_BORG_SDSS_TWEB["ranges"][5]   # in Mpc / h

# Dataframes 
jet_df                          = pd.read_excel(JET_ORIENT_EXCEL_DIR)        # Dataframe for jets
filament_df                     = pd.read_excel(FILAMENT_ORIENT_EXCEL_DIR)   # Dataframe for filaments

# Data from `JET_ORIENT_EXCEL_DIR` 
jet_pas                             = jet_df["best_angle (deg)"].to_numpy()
jet_right_ascensions                = jet_df["right_ascension (deg)"].to_numpy()
jet_declinations                    = jet_df["declination (deg)"].to_numpy()
redshifts                           = jet_df["redshift"].to_numpy()

# Data from `FILAMENT_ORIENT_EXCEL_DIR`
in_cluster_reconstruction           = filament_df["in_cluster_r"].to_numpy()
in_cluster_jump                     = filament_df["in_cluster_j"].to_numpy()

right_ascensions                    = filament_df["right_ascension (deg)"].to_numpy()
declinations                        = filament_df["declination (deg)"].to_numpy()
filament_pas_reconstruction         = filament_df["best_angle_r (az,alt)(deg)"].to_numpy()
voxel_indices_xyz_reconstruction    = filament_df["voxel_index_r (x,y,z)"].to_numpy()
filament_pas_jump                   = filament_df["best_angle_j (az,alt)(deg)"].to_numpy()
voxel_indices_xyz_jump              = filament_df["voxel_index_j (x,y,z)"].to_numpy()

# Second-level variables
probabilities                   = [probabilitiesVoid, probabilitiesSheet, probabilitiesFilament, probabilitiesCluster]
sideLengthPhysical              = comovingXMax - comovingXMin     # in Mpc / h
sideLengthVoxels                = densitiesMean.shape[0]          # in 1


# Update Excel Sheet
# Sets column headers for Excel Sheet 
if not os.path.exists(JET_FILAMENT_COMPARISON_EXCEL_DIR):
    columns = {
        "right_ascension (deg)"           : [],
        "declination (deg)"               : [],
        "jet_best_angle (deg)"            : [],
        "pa_r (deg)"                      : [],
        "pa_j (deg)"                      : [],
        "angle_difference_r (deg)"        : [],
        "angle_difference_j (deg)"        : [],
        "in_cluster_r"                    : [],
        "in_cluster_j"                    : [],

    }

    df = pd.DataFrame(columns = columns)
    df.to_excel(JET_FILAMENT_COMPARISON_EXCEL_DIR, index = False)

counter = 0

# === Creates entries for Excel Sheet ====
for i in list(range(0, len(right_ascensions))):

    counter += 1
    print(counter, end = " ")

    right_ascension             = right_ascensions[i]   # in deg
    declination                 = declinations[i]        # in deg
    in_cluster_reconstruction_bool   = in_cluster_reconstruction[i]
    in_cluster_jump_bool             = in_cluster_jump[i]
    matching_jet_index          = find_matching_index(float(f"{right_ascension:.6f}"), float(f"{declination:.6f}"), jet_right_ascensions, jet_declinations)

    if matching_jet_index == -1:
        continue

    voxel_index_xyz_reconstruction  = voxel_indices_xyz_reconstruction[i] # (x, y, z)
    filament_pa_reconstruction      = ast.literal_eval(filament_pas_reconstruction[i]) # (az, alt) in (deg)
    print(right_ascension, end = " ")
    voxel_index_xyz_jump            = voxel_indices_xyz_jump[i] # (x, y, z)
    filament_pa_jump                = ast.literal_eval(filament_pas_jump[i]) # (az, alt) in (deg)

    redshift                        = redshifts[matching_jet_index]
    print(redshift)
    jet_best_angle                  = jet_pas[matching_jet_index] # in deg

    filament_projection_pa_reconstruction = calculate_pa(
        voxel_index_xyz_reconstruction, filament_pa_reconstruction[0], filament_pa_reconstruction[1], right_ascension, declination
    )
    pa_difference_reconstruction    = np.abs(jet_best_angle - filament_projection_pa_reconstruction)
    if pa_difference_reconstruction > 90:
        pa_difference_reconstruction = 180 - pa_difference_reconstruction

    filament_projection_pa_jump              = calculate_pa(
        voxel_index_xyz_jump, filament_pa_jump[0], filament_pa_jump[1], right_ascension, declination
    )
    pa_difference_jump          =  np.abs(jet_best_angle - filament_projection_pa_jump)
    if pa_difference_jump > 90:
        pa_difference_jump = 180 - pa_difference_jump

    # Creates new entry into Excel sheet
    new_instance_data = {
        "right_ascension (deg)"           : right_ascension,
        "declination (deg)"               : declination,
        "jet_best_angle (deg)"            : jet_best_angle,
        "pa_r (deg)"                      : filament_projection_pa_reconstruction,
        "pa_j (deg)"                      : filament_projection_pa_jump,
        "angle_difference_r (deg)"        : pa_difference_reconstruction,
        "angle_difference_j (deg)"        : pa_difference_jump,
        "redshift"                        : redshift,
        "in_cluster_r"                    : in_cluster_reconstruction_bool,
        "in_cluster_j"                    : in_cluster_jump_bool,
    }

    df = pd.read_excel(JET_FILAMENT_COMPARISON_EXCEL_DIR)
    update_sheet(df, new_instance_data, JET_FILAMENT_COMPARISON_EXCEL_DIR)
