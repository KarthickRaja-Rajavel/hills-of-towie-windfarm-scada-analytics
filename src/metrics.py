from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from quality_control import data_quality

RATED_POWER_KW = 2300.0      # 2.3 MW rated power (Siemens SWT-2.3-93)
INTERVAL_HOURS = 10.0 / 60.0  # 10-minute SCADA interval in hours


def add_interval_energy(
    df: pd.DataFrame,
    power_col: str = "active_power_clean_kw",
) -> pd.DataFrame:
    
    """Add 10-minute interval energy columns (kWh and MWh)."""

    if power_col not in df.columns:
        raise KeyError(f"Missing required power column: {power_col}")

    out = df.copy()
    pwr_kw = pd.to_numeric(out[power_col], errors="coerce")
    out["energy_kwh"] = pwr_kw * INTERVAL_HOURS
    out["energy_mwh"] = out["energy_kwh"] / 1000.0
    return out


def summarize_by_turbine(
    df: pd.DataFrame,
    rated_power_kw: float = RATED_POWER_KW,
    ws_col: str = "wind_speed_clean_mps",
    power_col: str = "active_power_clean_kw",
) -> pd.DataFrame:
    
    """
    Summarizes energy production, mean wind speed, mean power, and capacity
    factor for each turbine.
    """

    if "turbine_id" not in df.columns:
        raise KeyError("Missing required 'turbine_id' column.")

    work = (
        add_interval_energy(df, power_col=power_col)
        if "energy_kwh" not in df.columns
        else df.copy()
    )

    summary = (
        work.groupby("turbine_id", dropna=True, observed=False)
        .agg(
            intervals=("energy_kwh", "count"),
            mean_ws_mps=(ws_col, "mean"),
            mean_power_kw=(power_col, "mean"),
            total_energy_kwh=("energy_kwh", "sum"),
            total_energy_mwh=("energy_mwh", "sum"),
        )
        .reset_index()
    )

    summary["observed_hours"] = summary["intervals"] * INTERVAL_HOURS
    summary["capacity_factor"] = np.where(
        summary["observed_hours"] > 0,
        summary["total_energy_kwh"] / (rated_power_kw * summary["observed_hours"]),
        np.nan,
    )

    return summary.sort_values("turbine_id").reset_index(drop=True)


def power_curve_by_wind_bin(
    df: pd.DataFrame,
    bin_width: float = 1.0,
    max_ws: float = 25.0,
    ws_col: str = "wind_speed_clean_mps",
    power_col: str = "active_power_clean_kw",
    exclude_below_rated_ref: bool = False,
) -> pd.DataFrame:
    
    """
    Groups wind speed measurements into bins and calculates the count,
    mean wind speed, mean power, and standard deviation of power for
    each turbine and wind speed bin.
    """

    if "turbine_id" not in df.columns:
        raise KeyError("Missing required 'turbine_id' column.")
    
    work = df.copy()

    if exclude_below_rated_ref and "is_below_rated_ref" in work.columns:
        work = work.loc[~work["is_below_rated_ref"].fillna(False)].copy()

    ws = pd.to_numeric(work[ws_col], errors="coerce")
    pwr = pd.to_numeric(work[power_col], errors="coerce")
    valid = ws.notna() & pwr.notna() & (ws >= 0.0) & (ws < max_ws)
    work = work.loc[valid].copy()

    edges = np.arange(0.0, max_ws + bin_width, bin_width)
    work["ws_bin"] = pd.cut(work[ws_col], bins=edges, right=False)

    curve = (
        work.groupby(["turbine_id", "ws_bin"], observed=False)
        .agg(
            count=(power_col, "count"),
            mean_ws_mps=(ws_col, "mean"),
            mean_power_kw=(power_col, "mean"),
            std_power_kw=(power_col, "std"),
        )
        .reset_index()
        .sort_values(["turbine_id", "ws_bin"])
        .reset_index(drop=True) 
    )
    return curve

