from pathlib import Path
import numpy as np
import pandas as pd

# 1. File paths and site constants (Siemens SWT-2.3-93 at Hill of Towie)
TURBINE_CSV = Path("Hill of Towie Dataset/2023/tblSCTurbine_2023_01.csv")
GRID_CSV = Path("Hill of Towie Dataset/2023/tblSCTurGrid_2023_01.csv")

STATION_OFFSET = 2304509  # StationId = wtg_number + 2304509 -> T01=2304510 .. T21=2304530
RATED_POWER_KW = 2300.0   # 2.3 MW rated power
MIN_WIND_MPS = 0.02       # Guard above 0.01 lower-limit wind speed artifact
MAX_WIND_MPS = 45.0


# 2. Load turbine and grid CSVs with latin1 encoding and parse UTC interval-end timestamps
turb = pd.read_csv(TURBINE_CSV, encoding="latin1", low_memory=False)
grid = pd.read_csv(GRID_CSV, encoding="latin1", low_memory=False)

turb["TimeStamp"] = pd.to_datetime(turb["TimeStamp"], utc=True, errors="coerce")
grid["TimeStamp"] = pd.to_datetime(grid["TimeStamp"], utc=True, errors="coerce")

print(f"Raw turbine rows: {len(turb):,} | Raw grid rows: {len(grid):,}")


# 3. Keep valid timestamps, map StationId -> T01..T21, sort, and deduplicate intervals
turb = turb.loc[turb["TimeStamp"].notna()].copy()
wtg_num = pd.to_numeric(turb["StationId"], errors="coerce") - STATION_OFFSET
valid_wtg = wtg_num.between(1, 21) & (wtg_num % 1 == 0)

turb["turbine_id"] = np.where(
    valid_wtg,
    pd.Series(wtg_num).where(valid_wtg).astype("Int64").map(lambda n: f"T{n:02d}" if pd.notna(n) else pd.NA),
    pd.NA,
)

turb = (
    turb.sort_values(["StationId", "TimeStamp"])
    .drop_duplicates(subset=["StationId", "TimeStamp"], keep="first")
    .reset_index(drop=True)
)

print(f"After timestamp + dedup on turbine rows: {len(turb):,}")

# 4. Deduplicate grid on (StationId, TimeStamp) and left-join active power (wtc_ActPower_mean)
grid_cols = [c for c in ["StationId", "TimeStamp", "wtc_ActPower_mean", "wtc_ReactPwr_mean"] if c in grid.columns]
#print (grid_cols)

grid_clean = (
    grid.loc[grid["TimeStamp"].notna(), grid_cols]
    .sort_values(["StationId", "TimeStamp"])
    .drop_duplicates(subset=["StationId", "TimeStamp"], keep="first")
)

df = turb.merge(grid_clean, on=["StationId", "TimeStamp"], how="left")
print(f"After merging tblSCTurGrid active power: {len(df):,}")



# 5. Wind speed QC (prefer active wind speed, fall back if needed, block 0.01 lower-limit artifact)
ws_col = next(
    (c for c in ["wtc_AcWindSp_mean", "wtc_PrWindSp_mean", "wtc_SeWindSp_mean"] if c in df.columns and df[c].notna().any()),
    None,
)
if ws_col is None:
    raise KeyError("No wind speed column found.")

ws = pd.to_numeric(df[ws_col], errors="coerce")
df = df.loc[ws.between(MIN_WIND_MPS, MAX_WIND_MPS, inclusive="both")].copy()
df["wind_speed_clean_mps"] = pd.to_numeric(df[ws_col], errors="coerce")
print(f"After wind speed QC ({ws_col}, >= {MIN_WIND_MPS} m/s): {len(df):,}")

# 6. Active power QC
pwr = pd.to_numeric(df["wtc_ActPower_mean"], errors="coerce")
df = df.loc[pwr.between(-0.10 * RATED_POWER_KW, 1.15 * RATED_POWER_KW, inclusive="both")].copy()
df["active_power_clean_kw"] = pd.to_numeric(df["wtc_ActPower_mean"], errors="coerce")
print(f"After active power QC: {len(df):,}")

print (df["wtc_ActualWindDirection_mean"].describe())

# 7. Additional fields (keep turbine-north label explicit)
if "wtc_ActualWindDirection_mean" in df.columns:
    wdir = pd.to_numeric(df["wtc_ActualWindDirection_mean"], errors="coerce")
    df["wind_dir_turbine_north_deg"] = np.where(wdir.notna(), np.mod(wdir, 360.0), np.nan)

if "wtc_PowerRef_endvalue" in df.columns:
    pref = pd.to_numeric(df["wtc_PowerRef_endvalue"], errors="coerce")
    df["is_below_rated_ref"] = pref.notna() & (pref < RATED_POWER_KW)

print("\nSample cleaned rows:")
cols_to_show = [c for c in ["TimeStamp", "turbine_id", "wind_speed_clean_mps", "active_power_clean_kw", "wind_dir_turbine_north_deg", "is_below_rated_ref"] if c in df.columns]
print(df[cols_to_show].head(10))
