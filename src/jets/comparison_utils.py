

def calculate_points_r(ra, dec):
    """

    """
    right_ascensions_matches = np.where(right_ascensions == ra)[0]
    declinations_matches = np.where(declinations == dec)[0]
    matched_index = -1
    if len(right_ascensions_matches) > 0 and len(declinations_matches) > 0:
        matched_index = int(next(iter(set(right_ascensions_matches) & set(declinations_matches))))

    return distances_comoving[matched_index]


def find_matching_index(ra, dec, ras, decs):

    possible_matches_ra = np.where(ras == ra)[0]
    possible_matches_dec = np.where(decs == dec)[0]
    matched_index = -1

    if len(possible_matches_ra) > 0 and len(possible_matches_dec) > 0:
        matched_index = int(next(iter(set(possible_matches_ra) & set(possible_matches_dec))))

    if matched_index == -1:
        print("Match from Jet Orientation catalogue not found for: "+str(ra)+" + "+str(dec))
        matched_index = -1

    return matched_index

def angle_to_unit_vector(az, alt):
    """

    """
    az, alt = math.radians(az), math.radians(alt)

    x = math.cos(alt) * math.cos(az)
    y = math.cos(alt) * math.sin(az)
    z = math.sin(alt)

    return numpy.array([x, y, z])

def calculate_f_perpendicular_unit(l_unit, f_unit):
    """

    """
    f_perpendicular             = np.array(f_unit - l_unit * np.dot(l_unit, f_unit))
    f_perpendicular_magnitude   = math.sqrt(sum(x**2 for x in f_perpendicular))
    f_perpendicular_unit        = f_perpendicular / f_perpendicular_magnitude

    return f_perpendicular_unit

def calculate_n_unit(ra, dec):
    """

    """
    ra, dec = math.radians(ra), math.radians(dec)

    x = -1 * math.sin(dec) * math.cos(ra)
    y = -1 * math.sin(dec) * math.sin(ra)
    z = math.cos(dec)

    return numpy.array([x, y, z])


def calculate_pa(voxel_index, filament_az, filament_alt, ra, dec):
    """

    """

    l_unit                      = angle_to_unit_vector(ra, dec)
    f_unit                      = angle_to_unit_vector(filament_az, filament_alt)
    f_perpendicular_unit        = calculate_f_perpendicular_unit(l_unit, f_unit)
    n_unit                      = calculate_n_unit(ra, dec)

    direction = np.dot(np.cross(n_unit, f_perpendicular_unit), l_unit)
    dot = np.dot(n_unit, f_perpendicular_unit)
    pa = np.arccos(np.clip(dot, -1, 1))

    if direction > 0:
        pa = -1 * pa + np.pi

    pa = math.degrees(pa)

    if math.isnan(pa):
        print("is_nan", np.dot(n_unit, f_perpendicular_unit))

    return pa

def update_sheet(df_existing, new_instance_data, excel_location):
    """

    """
    # Searches for existing entry for host galaxy using ra and dec
    match           = (df_existing["right_ascension (deg)"] == right_ascension) & (df_existing["declination (deg)"] == declination)
    if not match.empty:
        df_existing = df_existing[df_existing["right_ascension (deg)"] != right_ascension] # deletes matched entry

    df_new = pd.DataFrame([new_instance_data]).astype(df_existing.dtypes.to_dict())

    # Updates Excel sheet
    df_updated = pd.concat([df_existing, df_new], ignore_index=True)

    # Sorts Excel sheet by x index of central voxel and adjusts column size to accommodate data
    df_updated = df_updated.sort_values(by="right_ascension (deg)", ascending=True)

    # Adjusts width of Excel columns based on the widest cell
    with pd.ExcelWriter(excel_location, engine="xlsxwriter") as writer:
        df_updated.to_excel(writer, sheet_name="Sheet1", index=False)

        worksheet = writer.sheets["Sheet1"]

        for col_idx, col in enumerate(df_updated.columns):
            max_length = max(df_updated[col].astype(str).map(len).max(), len(col)) + 2
            worksheet.set_column(col_idx, col_idx, max_length)