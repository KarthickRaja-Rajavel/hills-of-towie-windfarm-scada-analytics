from pathlib import Path
import numpy as np
import pandas as pd

def data_quality (TURBINE_CSV, GRID_CSV, verbose=False):

    """
    Data quality function for Hill of Towie wind farm SCADA data.

    1. Converts timestamps from both turbine and grid CSV files to UTC datetime.

    2. Turbine data:
       - Removes rows with missing timestamps.
       - Maps StationId to turbine IDs (T01–T21).
       - Sorts by turbine ID and timestamp.
       - Removes duplicate turbine-timestamp records.

    3. Grid data:
       - Removes rows with missing timestamps.
       - Sorts by StationId and timestamp.
       - Removes duplicate station-timestamp records.
       - Merges selected grid columns (active and reactive power) with turbine data.

    4. Wind speed and active power quality control:
       - Selects the available wind speed column.
       - Flags valid/invalid wind speed and active power measurement.
       - Masks invalid values to NaN, and logs valid row counts when verbose

    5. Adds two derived columns:
       - Converts wind direction into a 0–360° turbine-north reference.
       - Indicates whether the power reference is below rated power.

    6. Displays a sample of the final processed columns.

    Returns:
        pd.DataFrame: Cleaned and processed SCADA dataset.
    """

    # 1. Site constants (Siemens SWT-2.3-93 at Hill of Towie)

    STATION_OFFSET = 2304509  # StationId = wtg_number + 2304509 -> T01=2304510 .. T21=2304530
    RATED_POWER_KW = 2300.0   # 2.3 MW rated power
    MIN_WIND_MPS = 0.02       # Guard above 0.01 lower-limit wind speed artifact
    MAX_WIND_MPS = 45.0


    # 2. Load turbine and grid CSVs with latin1 encoding and parse UTC interval-end timestamps
    turb = pd.read_csv(TURBINE_CSV, encoding="latin1", low_memory=False)
    grid = pd.read_csv(GRID_CSV, encoding="latin1", low_memory=False)

    turb["TimeStamp"] = pd.to_datetime(turb["TimeStamp"], utc=True, errors="coerce")
    grid["TimeStamp"] = pd.to_datetime(grid["TimeStamp"], utc=True, errors="coerce")

    if verbose:
        print(f"Raw turbine rows: {len(turb):,} | Raw grid rows: {len(grid):,}")


    # 3. Keep valid timestamps, map StationId -> T01..T21, sort, and deduplicate intervals
    turb = turb.loc[turb["TimeStamp"].notna()].copy()
    wtg_num = pd.to_numeric(turb["StationId"], errors="coerce") - STATION_OFFSET
    valid_wtg = wtg_num.between(1, 21) & (wtg_num % 1 == 0)

    turb["turbine_id"] = np.where(
        valid_wtg,
        wtg_num.astype("Int64").map(lambda n: f"T{n:02d}" if pd.notna(n) else pd.NA),
        pd.NA,
    )

    turb = (
        turb.sort_values(["StationId", "TimeStamp"])
        .drop_duplicates(subset=["StationId", "TimeStamp"], keep="first")
        .reset_index(drop=True)
    )
    if verbose:
        print(f"After timestamp + dedup on turbine rows: {len(turb):,}")


    # 4. Deduplicate grid on (StationId, TimeStamp) and left-join active power (wtc_ActPower_mean)

    grid = grid.loc[grid["TimeStamp"].notna()].copy()

    grid = (
        grid.sort_values(["StationId", "TimeStamp"])
        .drop_duplicates(subset=["StationId", "TimeStamp"], keep="first")
        .reset_index(drop=True)
    )
    grid_cols = [c for c in ["StationId", "TimeStamp", "wtc_ActPower_mean", "wtc_ReactPwr_mean"] if c in grid.columns]
    grid_clean = grid.loc[:,grid_cols].copy()

    df = turb.merge(grid_clean, on=["StationId", "TimeStamp"], how="left")
    if verbose:
        print(f"After merging tblSCTurGrid active power: {len(df):,}")


    # 5. Wind speed QC (prefer active wind speed, fall back if needed, block 0.01 lower-limit artifact)
    ws_col = next(
        (c for c in ["wtc_AcWindSp_mean", "wtc_PrWindSp_mean", "wtc_SeWindSp_mean"] if c in df.columns and df[c].notna().any()),
        None,
    )
    if ws_col is None:
        raise KeyError("No wind speed column found.")

    ws = pd.to_numeric(df[ws_col], errors="coerce")
    is_valid_ws = ws.between(MIN_WIND_MPS, MAX_WIND_MPS, inclusive="both").fillna(False)
    df["is_valid_ws"] = is_valid_ws
    df["wind_speed_clean_mps"] = ws.where(is_valid_ws, np.nan)
    if verbose:
        n_valid_ws = int(df["is_valid_ws"].sum())
        print(
            f"After wind speed QC ({ws_col}, >= {MIN_WIND_MPS} m/s): "
            f"{n_valid_ws:,} / {len(df):,} valid rows"
        )

    # 6. Active power QC
    pwr = pd.to_numeric(df["wtc_ActPower_mean"], errors="coerce")
    is_valid_pwr = pwr.between(-0.10 * RATED_POWER_KW, 1.15 * RATED_POWER_KW, inclusive="both").fillna(False)
    df["is_valid_pwr"] = is_valid_pwr
    df["active_power_clean_kw"] = pwr.where(is_valid_pwr, np.nan)
    if verbose:
        n_valid_pwr = int(df["is_valid_pwr"].sum())
        print(
            f"After active power QC: "
            f"{n_valid_pwr:,} / {len(df):,} valid rows"
        )


    # 7. Additional fields (keep turbine-north label explicit)
    if "wtc_ActualWindDirection_mean" in df.columns:
        wdir = pd.to_numeric(df["wtc_ActualWindDirection_mean"], errors="coerce")
        df["wind_dir_turbine_north_deg"] = np.where(wdir.notna(), np.mod(wdir, 360.0), np.nan)

    if "wtc_PowerRef_endvalue" in df.columns:
        pref = pd.to_numeric(df["wtc_PowerRef_endvalue"], errors="coerce")
        df["is_below_rated_ref"] = pref.notna() & (pref < RATED_POWER_KW)

    if verbose:
        print("\nSample cleaned rows:")
    cols_to_show = [c for c in ["TimeStamp", "turbine_id", "wind_speed_clean_mps", "is_valid_ws", "active_power_clean_kw", "is_valid_pwr", "wind_dir_turbine_north_deg", "is_below_rated_ref"] if c in df.columns]
    if verbose:
        print(df[cols_to_show].head(10)) 

    return (df)  



