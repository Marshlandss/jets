# Imports: standard library
import os
# Imports: third-party
from astropy.coordinates import SkyCoord
from astropy.io import fits
import numpy as np
import pandas as pd


def format_sheet(excel_location):
    """
    Sort the catalogue at 'excel_location' by right ascension and widen each column to fit its widest cell.
    Rewrites the file in place through the 'xlsxwriter' engine, so any formatting the file already carried is lost.

    Parameters
    ----------
    excel_location : path to an Excel catalogue with a 'right_ascension (deg)' column
    """
    df = pd.read_excel(excel_location)

    # Sort Excel sheet by x index of central voxel and adjusts column size to accommodate data
    df_updated = df.sort_values(by = "right_ascension (deg)", ascending = True)

    # Adjust width of Excel columns based on the widest cell
    with pd.ExcelWriter(excel_location, engine = "xlsxwriter") as writer:
        df_updated.to_excel(writer, sheet_name = "Sheet1", index = False)

        worksheet = writer.sheets["Sheet1"]

        for col_idx, col in enumerate(df_updated.columns):
            max_length = max(df_updated[col].astype(str).map(len).max(), len(col)) + 2
            worksheet.set_column(col_idx, col_idx, max_length)


def check_adjustment_status(ra, dec, m_list, sa_list):
    """
    Check what adjustment status is being applied based on the manually inputted lists:
    > manual and semi_automatic lists
    """

    status_mapping = {
        "m"       : m_list, # manual
        "sa"      : sa_list, # semi-automatic
    }

    for status, coord_list in status_mapping.items():
        for entry in coord_list:
            right_ascension, declination = map(float, entry[0].split("_"))

            if ra == right_ascension and dec == declination:
                return status

    return "a" # automatic


def check_if_file_exists_in_correct_location(adjustment_status, a_loc, sa_loc, m_loc):
    """
    Identifies if the current jet system has already been saved in to one of the folders.
    Checks if its adjustment_status aligns with the folder it has been saved to.
    """

    mapping = {"a" : a_loc, "sa" : sa_loc, "m" : m_loc}

    for status, save_location in mapping.items():
        if os.path.exists(save_location) :
            print("> File exists in location:", save_location)
            if adjustment_status == status :
                # File is saved to the correct folder
                print("> File exists in correct location.")
                return True
            else:
                # File exists in a folder, however not the correct folder
                print("> File does not exist in correct location... Removing files...")
                os.remove(save_location)
                return False

    # File does not exist in any folders
    print("> File does not exist yet.")
    return False


def defineJetSystemNames(rightAscensions, declinations):
    """
    Designate jet systems by their host galaxy coordinates (J2000), in the format 'JHHMMSS.s+DDMMSS', following the IAU
    recommendations for positional designations: coordinates are truncated, not rounded, and right ascension carries one
    more significant digit than declination (0.1 s of time spans 1.5" cos(declination) on the sky, comparable to 1" in
    declination). Integer arithmetic, rather than astropy's sexagesimal formatting, keeps the designations identical across
    astropy versions; astropy 6.1, for instance, rounds seconds from 59.0 upwards to the next minute.

    Host galaxy coordinates affect the inferred jet orientation, so a change in them should show in the designation.

    Parameters
    ----------
    rightAscensions : array_like
        Right ascensions of the host galaxies; in deg.
    declinations : array_like
        Declinations of the host galaxies; in deg.

    Returns
    -------
    np.ndarray of str
        Designations, one per jet system. Raises a ValueError if two jet systems receive the same designation.
    """
    rightAscensions = np.asarray(rightAscensions, dtype = float) % 360.                # in deg
    declinations    = np.asarray(declinations,    dtype = float)                       # in deg
    tenthsSecond    = np.floor(rightAscensions * 2400. + 1e-6).astype(np.int64)         # in 0.1 s of time; 1e-6 guards exact boundaries against rounding error
    arcseconds      = np.floor(np.abs(declinations) * 3600. + 1e-6).astype(np.int64)    # in arcsec; truncated towards zero
    names           = np.array([f"J{t // 36000:02d}{t // 600 % 60:02d}{t // 10 % 60:02d}.{t % 10:d}"
                                f"{'-' if d < 0 else '+'}{a // 3600:02d}{a // 60 % 60:02d}{a % 60:02d}"
                                for t, a, d in zip(tenthsSecond, arcseconds, declinations)])
    if len(set(names)) < len(names):
        raise ValueError("Two jet systems share a designation.")
    return names


def loadRedshifts(pathCatalogue, namesColumn, rightAscensionsReference, declinationsReference, separationMaximum = 1.):
    """
    Look up the host galaxy redshift of each jet system at ('rightAscensionsReference', 'declinationsReference') in the
    jet system catalogue at 'pathCatalogue', as that of the nearest catalogue row. Matching is by position rather than by
    designation, because stored designations may have been made under another convention or astropy version than the
    current 'defineJetSystemNames', so that recomputed designations need not equal stored ones. Only the three columns needed are read,
    so that a large catalogue (e.g. 'agn-v1.1.fits', 2.2 GB) need not fit in memory.

    Parameters
    ----------
    pathCatalogue            : path to a FITS table
    namesColumn              : dict; column names, with keys "rightAscension", "declination" and "redshift", as in
                               'SAMPLES' in 'config.py'
    rightAscensionsReference : array of shape (n,); host galaxy right ascensions to look up, in deg
    declinationsReference    : array of shape (n,); host galaxy declinations to look up, in deg
    separationMaximum        : float; largest allowed separation between a host and its catalogue row, in arcsec

    Returns
    -------
    array of shape (n,); redshifts, in 1. Raises a ValueError if a host has no catalogue row within 'separationMaximum',
    or if a second row within 'separationMaximum' lists a different redshift.
    """
    with fits.open(pathCatalogue, memmap = True) as listHDU:
        table       = listHDU[1].data
        coordinates = SkyCoord(np.array(table[namesColumn["rightAscension"]], dtype = float),
                               np.array(table[namesColumn["declination"]],    dtype = float), unit = "deg")
        redshifts   = np.array(table[namesColumn["redshift"]], dtype = float) # in 1
    coordinatesReference                = SkyCoord(rightAscensionsReference, declinationsReference, unit = "deg")
    indices, separations, _             = coordinatesReference.match_to_catalog_sky(coordinates)
    indicesSecond, separationsSecond, _ = coordinatesReference.match_to_catalog_sky(coordinates, nthneighbor = 2)
    areFar       = separations.arcsec > separationMaximum
    areAmbiguous = (separationsSecond.arcsec <= separationMaximum) & (redshifts[indicesSecond] != redshifts[indices])
    if np.any(areFar) or np.any(areAmbiguous):
        raise ValueError(f"'{os.path.basename(pathCatalogue)}': {np.sum(areFar)} hosts without a row within {separationMaximum} arcsec, "
                         f"{np.sum(areAmbiguous)} with rows of different redshifts within it.")
    return redshifts[indices]


def saveJetSystemNames(pathExcel):
    """
    Give the catalogue at 'pathExcel' a first column 'name' with jet system designations, replacing any existing one.
    """
    dataFrame = pd.read_excel(pathExcel)
    names     = defineJetSystemNames(dataFrame["right_ascension (deg)"], dataFrame["declination (deg)"])
    dataFrame = dataFrame.drop(columns = "name", errors = "ignore")
    dataFrame.insert(0, "name", names)
    dataFrame.to_excel(pathExcel, index = False)


def loadJetSystemNames(pathExcel):
    """
    Load the jet system designations from the catalogue at 'pathExcel'.
    """
    return pd.read_excel(pathExcel)["name"].to_numpy(dtype = str)
