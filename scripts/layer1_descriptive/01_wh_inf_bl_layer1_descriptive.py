"""Layer 1 descriptive analysis for wh_inf_bl.

This script reproduces the first-pass Layer 1 descriptive analysis for the
hourly derived infiltration dataset (`wh_inf_bl`). It is intentionally
descriptive and hypothesis-generating: it does not run significance tests and
does not make causal source-attribution claims.

Private data are not included in this repository. Point the script to the local
parquet export with IAQ_WH_INF_BL_PARQUET, or keep the default server path.

Example
-------
PowerShell:
    $env:IAQ_WH_INF_BL_PARQUET="E:/msc_2026_machine_learning_indoor_air/haihong/processed/wh_inf_bl.parquet"
    py scripts/layer1_descriptive/01_wh_inf_bl_layer1_descriptive.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_PARQUET = (
    "E:/msc_2026_machine_learning_indoor_air/haihong/processed/wh_inf_bl.parquet"
)
DEFAULT_OUTPUT_DIR = "outputs/layer1_descriptive"

WHO_ANNUAL_PM25 = 5.0
WHO_24H_PM25 = 15.0
UK_AMCT_PM25 = 10.0


def read_inputs() -> pd.DataFrame:
    parquet_path = Path(os.environ.get("IAQ_WH_INF_BL_PARQUET", DEFAULT_PARQUET))
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Could not find wh_inf_bl parquet at {parquet_path}. "
            "Set IAQ_WH_INF_BL_PARQUET to the local parquet path."
        )
    return pd.read_parquet(parquet_path)


def prepare_layer1_cohorts(df: pd.DataFrame) -> dict[str, pd.DataFrame | set[str]]:
    """Prepare the three Layer 1 cohorts used in the descriptive analysis."""
    mask_quality = (
        (df["r"] > 0.36)
        & (df["error"] < 0.25)
        & (df["inf"] > 0)
        & (df["inf"] < 1.25)
    )
    quality = df[mask_quality].copy()
    quality_homes = set(quality["HomeID"].unique())

    # Exposure cohort: all available hourly indoor PM2.5 rows among the 72
    # homes that pass the infiltration quality filter at least once.
    exposure = df[df["HomeID"].isin(quality_homes) & df["pm25i"].notna()].copy()

    # Baseline-complete cohort: quality rows where both indoor and outdoor PM2.5
    # are available. inf is already non-missing and positive by construction.
    baseline_complete = quality[
        quality["pm25i"].notna() & quality["pm25o"].notna()
    ].copy()

    for frame in (exposure, quality, baseline_complete):
        for col in ["HomeID", "CampaignID", "Room"]:
            if isinstance(frame[col].dtype, pd.CategoricalDtype):
                frame[col] = frame[col].cat.remove_unused_categories()
        frame["season"] = frame["date"].dt.month.isin([10, 11, 12, 1, 2, 3]).map(
            {True: "heating", False: "non_heating"}
        )

    return {
        "quality": quality,
        "quality_homes": quality_homes,
        "exposure": exposure,
        "baseline_complete": baseline_complete,
    }


def describe_home_coverage(quality: pd.DataFrame) -> pd.Series:
    home_counts = quality.groupby("HomeID", observed=True).size().sort_values()
    print("\n[Block 1] Per-home quality-row count distribution")
    print(home_counts.describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]).round(1))
    print("\nSparse homes (bottom 5):")
    print(home_counts.head(5))
    print("\nRich homes (top 5):")
    print(home_counts.tail(5))

    print("\nQuality rows by campaign and room:")
    print(pd.crosstab(quality["CampaignID"], quality["Room"], margins=True))
    return home_counts


def describe_pm25i(exposure: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_home = exposure.groupby("HomeID", observed=True)["pm25i"].agg(
        mean="mean",
        median="median",
        max="max",
        p95=lambda s: s.quantile(0.95),
        p99=lambda s: s.quantile(0.99),
        iqr=lambda s: s.quantile(0.75) - s.quantile(0.25),
        hours="size",
    )

    print("\n[Block 2] Across-home distribution of per-home PM2.5 stats")
    print(per_home.describe(percentiles=[0.25, 0.50, 0.75]).round(2))

    unit_pm25i = (
        exposure.groupby(["HomeID", "CampaignID", "Room"], observed=True)["pm25i"]
        .median()
        .reset_index(name="median_pm25i")
    )

    print("\nMedian PM2.5 by room, based on HomeID-CampaignID-Room units")
    print(
        unit_pm25i.groupby("Room", observed=True)["median_pm25i"]
        .describe(percentiles=[0.25, 0.50, 0.75])
        .round(2)
    )

    print("\nMedian PM2.5 by campaign, based on HomeID-CampaignID-Room units")
    print(
        unit_pm25i.groupby("CampaignID", observed=True)["median_pm25i"]
        .describe(percentiles=[0.25, 0.50, 0.75])
        .round(2)
    )

    return per_home, unit_pm25i


def describe_infiltration(quality: pd.DataFrame) -> pd.DataFrame:
    unit_inf = (
        quality.groupby(["HomeID", "CampaignID", "Room"], observed=True)["inf"]
        .median()
        .reset_index(name="median_inf")
    )

    print("\n[Block 3] Median infiltration factor by room")
    print(
        unit_inf.groupby("Room", observed=True)["median_inf"]
        .describe(percentiles=[0.25, 0.50, 0.75])
        .round(3)
    )

    print("\nMedian infiltration factor by campaign")
    print(
        unit_inf.groupby("CampaignID", observed=True)["median_inf"]
        .describe(percentiles=[0.25, 0.50, 0.75])
        .round(3)
    )
    return unit_inf


def describe_keep_rates(
    df: pd.DataFrame, quality: pd.DataFrame, quality_homes: set[str]
) -> tuple[pd.Series, pd.DataFrame]:
    raw_72 = df[df["HomeID"].isin(quality_homes)]
    raw_per_home = raw_72.groupby("HomeID", observed=True).size()
    qual_per_home = quality.groupby("HomeID", observed=True).size()
    keep_rate = (qual_per_home / raw_per_home * 100).sort_values()

    print("\n[Block 4] Per-home quality keep-rate distribution (%)")
    print(keep_rate.describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]).round(1))
    print("\nLowest keep-rate homes:")
    print(keep_rate.head(5).round(1))

    raw_unit = (
        raw_72.groupby(["HomeID", "CampaignID", "Room"], observed=True)
        .size()
        .rename("raw_rows")
    )
    quality_unit = (
        quality.groupby(["HomeID", "CampaignID", "Room"], observed=True)
        .size()
        .rename("quality_rows")
    )
    unit_keep = (
        raw_unit.to_frame()
        .join(quality_unit, how="left")
        .fillna({"quality_rows": 0})
        .reset_index()
    )
    unit_keep["keep_rate_pct"] = (
        unit_keep["quality_rows"] / unit_keep["raw_rows"] * 100
    )

    print("\nUnit-level keep rate by campaign (%)")
    print(
        unit_keep.groupby("CampaignID", observed=True)["keep_rate_pct"]
        .describe(percentiles=[0.25, 0.50, 0.75])
        .round(1)
    )

    print("\nUnit-level keep rate by room (%)")
    print(
        unit_keep.groupby("Room", observed=True)["keep_rate_pct"]
        .describe(percentiles=[0.25, 0.50, 0.75])
        .round(1)
    )
    return keep_rate, unit_keep


def block5_coverage_and_sensitivity(
    exposure: pd.DataFrame, quality: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Index, pd.Index]:
    cov = exposure.groupby(["HomeID", "season"], observed=True).size().unstack(fill_value=0)
    cov.columns.name = None

    print("\n[Block 5 Step 1] Season coverage")
    print("Season totals (valid hours):")
    print(cov.sum())
    print("\nHomes contributing to each season (>0 hours):")
    print((cov > 0).sum())
    both_homes = cov[(cov["heating"] > 0) & (cov["non_heating"] > 0)].index
    print(f"\nHomes with data in both seasons: {len(both_homes)} / 72")

    for season in ["heating", "non_heating"]:
        total = cov[season].sum()
        top5 = cov[season].sort_values(ascending=False).head(5).sum()
        print(f"{season}: top-5 homes hold {top5 / total * 100:.1f}% of {total:,} hours")

    both = cov.loc[both_homes]
    print("\nAmong both-season homes, per-home hours by season:")
    print(both.describe(percentiles=[0.25, 0.50, 0.75]).round(0))

    exp_hours = exposure.groupby("HomeID", observed=True).size()
    drop_pm = exp_hours.nsmallest(7).index
    pm_keep = exposure[~exposure["HomeID"].isin(drop_pm)]
    unit_pm = pm_keep.groupby(["HomeID", "CampaignID", "Room"], observed=True)["pm25i"].median()

    qual_hours = quality.groupby("HomeID", observed=True).size()
    drop_inf = qual_hours.nsmallest(7).index
    inf_keep = quality[~quality["HomeID"].isin(drop_inf)]
    unit_inf = inf_keep.groupby(["HomeID", "CampaignID", "Room"], observed=True)["inf"].median()

    print("\n[Block 5 Step 2] Low-coverage sensitivity")
    print("PM2.5 median by room after dropping lowest-coverage 7 homes:")
    print(unit_pm.groupby("Room", observed=True).median().round(2))
    print("\nInf median by room after dropping lowest-coverage 7 homes:")
    print(unit_inf.groupby("Room", observed=True).median().round(3))

    return cov, drop_pm, drop_inf


def block5_tail_and_typology(exposure: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    per_home_tail = (
        exposure.groupby("HomeID", observed=True)["pm25i"].quantile([0.95, 0.99]).unstack()
    )
    per_home_tail.columns = ["p95", "p99"]

    print("\n[Block 5 Step 3] Across-home p95/p99")
    print(per_home_tail.describe(percentiles=[0.25, 0.50, 0.75]).round(2))

    print("\nTop 10 single-hour PM2.5 values:")
    print(
        exposure.nlargest(10, "pm25i")[
            ["HomeID", "CampaignID", "Room", "date", "pm25i"]
        ].to_string(index=False)
    )
    print(
        f"\nHours with PM2.5 > 500: {(exposure['pm25i'] > 500).sum()} | "
        f"> 1000: {(exposure['pm25i'] > 1000).sum()}"
    )

    ph_stats = exposure.groupby("HomeID", observed=True)["pm25i"].agg(
        median="median",
        p99=lambda s: s.quantile(0.99),
    )
    ph_stats["p99_median_ratio"] = ph_stats["p99"] / ph_stats["median"]
    typical_median = ph_stats["median"].median()
    high_baseline = ph_stats[ph_stats["median"] > 10 * typical_median]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(ph_stats["p99_median_ratio"], bins=20, edgecolor="black")
    axes[0].set_xlabel("per-home p99 / median")
    axes[0].set_ylabel("n homes")
    axes[0].set_title("Spikiness distribution")
    axes[1].scatter(ph_stats["median"], ph_stats["p99_median_ratio"], alpha=0.6)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("per-home median PM2.5 (log)")
    axes[1].set_ylabel("p99 / median")
    axes[1].set_title("Baseline vs spikiness")
    fig.tight_layout()
    fig.savefig(output_dir / "home_typology_spectrum.png", dpi=200)
    plt.close(fig)

    print(f"\nTypical per-home median: {typical_median:.2f} ug/m3")
    print(f"Homes with median >10x typical: {len(high_baseline)}")
    print(high_baseline.round(1).sort_values("median", ascending=False))
    return ph_stats


def block5_guidelines_and_season(exposure: pd.DataFrame) -> pd.DataFrame:
    per_home = exposure.groupby("HomeID", observed=True)["pm25i"].agg(["mean", "median"])
    print("\n[Block 5 Step 4] Contextual guideline-value comparison")
    print("Per-home MEAN vs guideline values (contextual only):")
    for name, value in [
        ("WHO annual value (5)", WHO_ANNUAL_PM25),
        ("UK AMCT value (10)", UK_AMCT_PM25),
        ("WHO 24h value (15)", WHO_24H_PM25),
    ]:
        n = (per_home["mean"] > value).sum()
        print(f"  homes with per-home mean above {name}: {n}/72 ({n / 72 * 100:.0f}%)")

    print("\nPer-home MEDIAN vs guideline values (contextual only):")
    for name, value in [
        ("WHO annual value (5)", WHO_ANNUAL_PM25),
        ("UK AMCT value (10)", UK_AMCT_PM25),
        ("WHO 24h value (15)", WHO_24H_PM25),
    ]:
        n = (per_home["median"] > value).sum()
        print(f"  homes with per-home median above {name}: {n}/72 ({n / 72 * 100:.0f}%)")

    cov = exposure.groupby(["HomeID", "season"], observed=True).size().unstack(fill_value=0)
    both_homes = cov[(cov["heating"] > 0) & (cov["non_heating"] > 0)].index
    both_season = exposure[exposure["HomeID"].isin(both_homes)]

    print("\n[Block 5 Step 5] Within-home seasonal medians")
    print("Season x campaign row counts among both-season homes:")
    print(pd.crosstab(both_season["season"], both_season["CampaignID"]))

    season_medians = (
        both_season.groupby(["HomeID", "season"], observed=True)["pm25i"]
        .median()
        .unstack()
    )
    season_medians["diff_heating_minus_non_heating"] = (
        season_medians["heating"] - season_medians["non_heating"]
    )
    print("\nPer-home seasonal median PM2.5:")
    print(
        season_medians[
            ["heating", "non_heating", "diff_heating_minus_non_heating"]
        ].describe(percentiles=[0.25, 0.50, 0.75]).round(2)
    )
    print(f"\nHomes heating > non-heating: {(season_medians['diff_heating_minus_non_heating'] > 0).sum()} / {len(season_medians)}")
    print(f"Homes non-heating > heating: {(season_medians['diff_heating_minus_non_heating'] < 0).sum()} / {len(season_medians)}")
    return season_medians


def block5_baseline_overlay(
    df: pd.DataFrame,
    quality: pd.DataFrame,
    quality_homes: set[str],
    baseline_complete: pd.DataFrame,
    output_dir: Path,
) -> None:
    bc = baseline_complete.copy()
    bc["baseline"] = bc["pm25o"] * bc["inf"]
    bc["baseline_clipped"] = bc["pm25o"].clip(lower=0) * bc["inf"]

    hours_bc = bc.groupby("HomeID", observed=True).size()
    raw_h = df[df["HomeID"].isin(quality_homes)].groupby("HomeID", observed=True).size()
    keep_rate = quality.groupby("HomeID", observed=True).size() / raw_h * 100
    excess_median = (bc["pm25i"] - bc["baseline"]).groupby(bc["HomeID"], observed=True).median()

    top_coverage = hours_bc.nlargest(20).index
    representative_home = (
        (keep_rate[keep_rate.index.isin(top_coverage)] - keep_rate.median())
        .abs()
        .idxmin()
    )

    flagged = {"WH034", "WH086"}
    well_covered = hours_bc[hours_bc > hours_bc.median()].index
    high_excess_candidates = excess_median[
        excess_median.index.isin(well_covered) & ~excess_median.index.isin(flagged)
    ]
    high_excess_home = high_excess_candidates.idxmax()

    print("\n[Block 5 Step 6] Baseline overlay homes")
    print(
        f"Representative home: {representative_home} | "
        f"keep-rate {keep_rate[representative_home]:.1f}% | "
        f"hours {hours_bc[representative_home]}"
    )
    print(
        f"High-excess home: {high_excess_home} | "
        f"excess median {excess_median[high_excess_home]:.2f} | "
        f"hours {hours_bc[high_excess_home]}"
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    for ax, home, label in zip(
        axes,
        [representative_home, high_excess_home],
        ["A: representative coverage/quality", "B: high median excess"],
    ):
        subset = bc[bc["HomeID"] == home].sort_values("date")
        ax.plot(subset["date"], subset["pm25i"], lw=0.6, label="indoor PM2.5")
        ax.plot(subset["date"], subset["baseline"], lw=0.6, alpha=0.8, label="pm25o x inf")
        ax.plot(
            subset["date"],
            subset["baseline_clipped"],
            lw=0.5,
            alpha=0.5,
            label="clipped pm25o x inf",
        )
        ax.set_title(f"Home {label}")
        ax.set_ylabel("PM2.5 (ug/m3)")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Exploratory baseline overlay; interpretation pending Dr. Vu confirmation"
    )
    fig.tight_layout()
    fig.savefig(output_dir / "baseline_overlay_exploratory.png", dpi=200)
    plt.close(fig)


def write_outputs(
    output_dir: Path,
    per_home: pd.DataFrame,
    unit_pm25i: pd.DataFrame,
    unit_inf: pd.DataFrame,
    keep_rate: pd.Series,
    unit_keep: pd.DataFrame,
    season_medians: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_home.to_csv(output_dir / "per_home_pm25i_summary.csv")
    unit_pm25i.to_csv(output_dir / "unit_home_campaign_room_pm25i.csv", index=False)
    unit_inf.to_csv(output_dir / "unit_home_campaign_room_inf.csv", index=False)
    keep_rate.rename("keep_rate_pct").to_csv(output_dir / "per_home_keep_rate.csv")
    unit_keep.to_csv(output_dir / "unit_keep_rate.csv", index=False)
    season_medians.to_csv(output_dir / "paired_season_medians.csv")


def main() -> None:
    output_dir = Path(os.environ.get("IAQ_OUTPUT_DIR", DEFAULT_OUTPUT_DIR))
    output_dir.mkdir(parents=True, exist_ok=True)

    df = read_inputs()
    cohorts = prepare_layer1_cohorts(df)
    quality = cohorts["quality"]
    quality_homes = cohorts["quality_homes"]
    exposure = cohorts["exposure"]
    baseline_complete = cohorts["baseline_complete"]

    print(f"Raw df: {df.shape}")
    print(f"Quality cohort: {quality.shape} | homes: {quality['HomeID'].nunique()}")
    print(f"Exposure cohort: {exposure.shape} | homes: {exposure['HomeID'].nunique()}")
    print(
        f"Baseline-complete cohort: {baseline_complete.shape} | "
        f"homes: {baseline_complete['HomeID'].nunique()}"
    )

    describe_home_coverage(quality)
    per_home, unit_pm25i = describe_pm25i(exposure)
    unit_inf = describe_infiltration(quality)
    keep_rate, unit_keep = describe_keep_rates(df, quality, quality_homes)
    block5_coverage_and_sensitivity(exposure, quality)
    block5_tail_and_typology(exposure, output_dir)
    season_medians = block5_guidelines_and_season(exposure)
    block5_baseline_overlay(df, quality, quality_homes, baseline_complete, output_dir)

    write_outputs(
        output_dir,
        per_home,
        unit_pm25i,
        unit_inf,
        keep_rate,
        unit_keep,
        season_medians,
    )
    print(f"\nSaved non-private derived summaries and figures to: {output_dir}")


if __name__ == "__main__":
    main()
