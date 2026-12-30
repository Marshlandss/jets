"""
"""
# Imports: standard library
import ast
# Imports: third-party
from astropy.io import fits
import numpy as np
import pandas as pd
# Imports: first-party
from jets.catalogue_utils import import_data, find_matching_index
from jets.paths import DIR_OUTPUT

# Initialize settings.
jet_data_Mpc      = DIR_OUTPUT / "catalogues" / f"catalogue_jet_Mpc.xlsx"
filament_data_Mpc = DIR_OUTPUT / "catalogues" / f"catalogue_filament_Mpc_mean.xlsx"
pa_data_Mpc       = DIR_OUTPUT / "catalogues" / f"catalogue_jet_filament_comparison_Mpc_mean.xlsx"
jet_data_kpc      = DIR_OUTPUT / "catalogues" / f"catalogue_jet_kpc.xlsx"
filament_data_kpc = DIR_OUTPUT / "catalogues" / f"catalogue_filament_kpc_mean.xlsx"
pa_data_kpc       = DIR_OUTPUT / "catalogues" / f"catalogue_jet_filament_comparison_kpc_mean.xlsx"

# === load in data ===
jet_df_Mpc      = pd.read_excel(jet_data_Mpc)
filament_df_Mpc = pd.read_excel(filament_data_Mpc)
pa_df_Mpc       = pd.read_excel(pa_data_Mpc)
jet_df_kpc      = pd.read_excel(jet_data_kpc)
filament_df_kpc = pd.read_excel(filament_data_kpc)
pa_df_kpc       = pd.read_excel(pa_data_kpc)

# === accessing columns ===
ra       = import_data(filament_df_kpc, filament_df_Mpc, 'right_ascension (deg)')
dec      = import_data(filament_df_kpc, filament_df_Mpc, 'declination (deg)')
redshift = import_data(pa_df_kpc, pa_df_Mpc, 'redshift')

# matching jet array to filament array
jet_PA                    = []
length_angular_means      = []
adjustment_method         = []
sub_used                  = []
jet_ra                    = import_data(jet_df_kpc, jet_df_Mpc, 'right_ascension (deg)')
jet_dec                   = import_data(jet_df_kpc, jet_df_Mpc, 'declination (deg)')
full_jet_PA               = import_data(jet_df_kpc, jet_df_Mpc, 'best_angle (deg)')
full_length_angular_means = import_data(jet_df_kpc, jet_df_Mpc, 'length_angular_means') # in arcmin
full_adjustment_method    = import_data(jet_df_kpc, jet_df_Mpc, 'adjustment_status')
full_sub_used             = import_data(jet_df_kpc, jet_df_Mpc, 'subtraction_used')
found                     = 0
for r, d in zip(ra, dec):
    index = find_matching_index(r, d, jet_ra, jet_dec)
    if index != -1:
        print(r, d)
        length_angular_means.append(full_length_angular_means[index])
        print(full_length_angular_means[index])
        print()

        jet_PA.append(full_jet_PA[index])
        adjustment = full_adjustment_method[index]
        if adjustment == "auto":
            adjustment = "A"
        elif adjustment == "manual":
            adjustment = "M"
        elif adjustment == "some_manual":
            adjustment = "S"
        else:
            adjustment = "NA"
            print("error")
        adjustment_method.append(adjustment)

        used = str(full_sub_used[index]).strip().lower() == "true"
        sub_used.append(used)

        found += 1
print("Found", found, "/", len(ra))

col_density_dm = import_data(filament_df_kpc, filament_df_Mpc, 'column_density_r (g/m^2)')
col_density_am = import_data(filament_df_kpc, filament_df_Mpc, 'column_density_j (g/m^2)')

# separating az and alt
filament_3D_dm     = import_data(filament_df_kpc, filament_df_Mpc, 'best_angle_r (az,alt)(deg)')
filament_3D_dm_az  = []
filament_3D_dm_alt = []
for angle in filament_3D_dm:
    arr = np.array(ast.literal_eval(angle))
    filament_3D_dm_az.append(arr[0])
    filament_3D_dm_alt.append(arr[1])

filament_3D_am     = import_data(filament_df_kpc, filament_df_Mpc, 'best_angle_j (az,alt)(deg)')
filament_3D_am_az  = []
filament_3D_am_alt = []
for angle in filament_3D_am:
    arr = np.array(ast.literal_eval(angle))
    filament_3D_am_az.append(arr[0])
    filament_3D_am_alt.append(arr[1])

filament_pa_dm = import_data(pa_df_kpc, pa_df_Mpc, 'pa_r (deg)')
filament_pa_am = import_data(pa_df_kpc, pa_df_Mpc, 'pa_j (deg)')
pa_diff_dm     = import_data(pa_df_kpc, pa_df_Mpc, 'angle_difference_r (deg)')
pa_diff_am     = import_data(pa_df_kpc, pa_df_Mpc, 'angle_difference_j (deg)')
in_cluster     = import_data(pa_df_kpc, pa_df_Mpc, 'in_cluster_r')
in_cluster     = np.array([
    str(value).strip().lower() == "true"
    for value in in_cluster
])

# inspect data
print(pa_df_kpc.head())

# save location
save_loc = DIR_OUTPUT / "catalogues" / f"summary_catalogue.fits"

# === data columns ===
c_ras                  = fits.Column(name = 'right_ascension (deg)', format = 'D', array = ra)
c_decs                 = fits.Column(name = 'declination (deg)', format = 'D', array = dec)
c_redshifts            = fits.Column(name = 'redshift', format = 'D', array = redshift)
c_length_angular_means = fits.Column(name = 'length_angular_means (arcmin)', format = 'D', array = length_angular_means)
c_jet_pas              = fits.Column(name = 'jet_PA (deg)', format = 'D', array = jet_PA)
c_sub_used             = fits.Column(name = 'sub_used', format = 'L', array = sub_used)
c_adjustment_method    = fits.Column(name = 'adjustment_method', format = 'A', array = adjustment_method)
c_dm_col_densities     = fits.Column(name = 'direct_col_density (g/m^-2)', format = 'D', array = col_density_dm)
c_am_col_densities     = fits.Column(name = 'adjusted_col_density (g/m^-2)', format = 'D', array = col_density_am)
c_dm_filament_pa_az    = fits.Column(name = r'direct_3D_filament_angle_phi_f (deg)', format = 'I', array = filament_3D_dm_az)
c_dm_filament_pa_alt   = fits.Column(name = r'direct_3D_filament_angle_theta_f (deg)', format = 'I', array = filament_3D_dm_alt)
c_am_filament_pa_az    = fits.Column(name = r'adjusted_3D_filament_angle_phi_f (deg)', format = 'I', array = filament_3D_am_az)
c_am_filament_pa_alt   = fits.Column(name = r'adjusted_3D_filament_angle_theta_f (deg)', format = 'I', array = filament_3D_am_alt)
c_dm_filament_pa       = fits.Column(name = 'direct_filament_PA (deg)', format = 'D', array = filament_pa_dm)
c_am_filamant_pa       = fits.Column(name = 'adjusted_filament_PA (deg)', format = 'D', array = filament_pa_am)
c_dm_pa_diff           = fits.Column(name = 'direct_PA_difference (deg)', format = 'D', array = pa_diff_dm)
c_am_pa_diff           = fits.Column(name = 'adjusted_PA_difference (deg)', format = 'D', array = pa_diff_am)
c_in_cluster           = fits.Column(name = 'in_cluster', format = 'L', array = in_cluster)

# combine columns
cols = fits.ColDefs([
    c_ras, c_decs, c_length_angular_means, c_redshifts,
    c_jet_pas, c_sub_used, c_adjustment_method,
    c_dm_col_densities, c_am_col_densities,
    c_dm_filament_pa_az, c_dm_filament_pa_alt, c_am_filament_pa_az, c_am_filament_pa_alt,
    c_dm_filament_pa, c_am_filamant_pa, c_dm_pa_diff, c_am_pa_diff,
    c_in_cluster
])

# create binary table HDU
hdu = fits.BinTableHDU.from_columns(cols)

# write to file
hdu.writeto(save_loc, overwrite = True)

# open file
with fits.open(save_loc) as hdu1:
    data = hdu1[1].data
    print(data)
