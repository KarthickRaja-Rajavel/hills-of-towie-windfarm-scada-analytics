from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
from quality_control import data_quality
from metrics import RATED_POWER_KW, power_curve_by_wind_bin


def plot_power_curve(turbine_csv, grid_csv, turbine=None, output_path=None, save=False, show=True) -> None:

    """
    Plots the power curve for an individual turbine or the entire wind farm.

    1. Uses the `data_quality` function to clean and filter valid wind speed
    and power data.
    2. Uses the `power_curve_by_wind_bin` function to group wind speed
    measurements into bins and calculate the mean wind speed and power.
    3. Plots the power curve for the selected turbine or aggregates the
    individual turbine curves to represent the entire wind farm.
    """

    # Input paths
    turbine_csv = Path(turbine_csv)
    grid_csv = Path(grid_csv)

    # Check input files
    if not turbine_csv.exists():
        raise FileNotFoundError(f"Turbine CSV not found: {turbine_csv}")

    if not grid_csv.exists():
        raise FileNotFoundError(f"Grid CSV not found: {grid_csv}")

    # Extract dates from filenames
    turbine_date = turbine_csv.stem.split("_")[-2:]
    grid_date = grid_csv.stem.split("_")[-2:]

    # Convert to year and month
    turbine_year, turbine_month = map(int, turbine_date)
    grid_year, grid_month = map(int, grid_date)

    # Compare dates
    if (turbine_year, turbine_month) != (grid_year, grid_month):
        warnings.warn(
            f"Month/year mismatch! "
            f"Turbine data: {turbine_month:02d}/{turbine_year}, "
            f"Grid data: {grid_month:02d}/{grid_year}",
            UserWarning
        )

    # Format plot date
    month_year = datetime(turbine_year, turbine_month, 1).strftime("%B %Y")
        

    # Process data
    df = data_quality(turbine_csv, grid_csv)
    curve = power_curve_by_wind_bin(df)


    # Select data depending on turbine selection
    if turbine is not None:

        plot_data = df.loc[df["turbine_id"] == turbine]
        plot_curve = curve.loc[curve["turbine_id"] == turbine]

        if plot_data.empty:
            raise ValueError(f"No data found for turbine {turbine}")

        if plot_curve.empty:
            raise ValueError(f"No power curve found for turbine {turbine}")

        # Individual turbine mean curve
        mean_curve = plot_curve

        plot_title = f"Hill of Towie — {turbine} Power Curve ({month_year})"

    else:

        plot_data = df

        # Aggregate across turbines per wind bin
        mean_curve = (
            curve.groupby("ws_bin", observed=False, as_index=False)
            .agg(
                mean_ws_mps=("mean_ws_mps", "mean"),
                mean_power_kw=("mean_power_kw", "mean"),
            )
            .dropna(subset=["mean_ws_mps", "mean_power_kw"])
        )

        plot_title = f"Hill of Towie — Farm Power Curve ({month_year})"

    # Create plot
    fig, ax = plt.subplots(figsize=(8, 4.5))

    # Individual SCADA observations
    ax.scatter(
        plot_data["wind_speed_clean_mps"],
        plot_data["active_power_clean_kw"],
        color="steelblue",
        alpha=0.25,
        s=10,
        label="SCADA Observations",
    )

    # Mean power curve
    ax.plot(
        mean_curve["mean_ws_mps"],
        mean_curve["mean_power_kw"],
        color="red",
        marker="o",
        linewidth=2,
        label="Mean Power Curve",
    )

    # Rated power reference
    ax.axhline(
        RATED_POWER_KW,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"Rated Power ({RATED_POWER_KW:.0f} kW)",
    )

    ax.set_title(plot_title)
    ax.set_xlabel("Wind Speed (m/s)")
    ax.set_ylabel("Active Power (kW)")
    ax.set_xlim(0, 25)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    # Show
    if show:
        plt.show()


    if save:

        # Output path
        if output_path is None:
            output_path = Path("outputs/power_curve.png")
                
        output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        print(f"Saved plot to {output_path}")

    plt.close(fig)
    



if __name__ == "__main__":
    TURBINE_CSV_FEB = "Hill of Towie Dataset/2023/tblSCTurbine_2023_05.csv"
    GRID_CSV_FEB = "Hill of Towie Dataset/2023/tblSCTurGrid_2023_06.csv"

    plot_power_curve(turbine_csv=TURBINE_CSV_FEB, grid_csv=GRID_CSV_FEB)


