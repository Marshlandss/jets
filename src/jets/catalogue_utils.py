import numpy as np

def import_data (df_kpc, df_Mpc, col_name):
    return np.concatenate([np.array(df_kpc[col_name]), np.array(df_Mpc[col_name])])

def find_matching_index(ra, dec, ras, decs):

    possible_matches_ra = np.where(ras == ra)[0]
    possible_matches_dec = np.where(decs == dec)[0]
    matched_index = -1

    if len(possible_matches_ra) > 0 and len(possible_matches_dec) > 0:
        matched_index = int(next(iter(set(possible_matches_ra) & set(possible_matches_dec))))

    if matched_index == -1:
        return -1

    return matched_index