"""Layer 2 feasibility utilities for indoor PM2.5 event phenotyping.

This module contains the core public code extracted from the Layer 2
feasibility work. It intentionally contains no private data, no result files,
and no hard-coded home identifiers.

Scientific boundaries:
    - Detected "events" are indoor PM2.5 elevations above a local baseline.
      They are not automatically cooking events or confirmed indoor sources.
    - The legacy event file, if supplied, is a benchmark, not ground truth.
    - Temperature is treated as a heat-associated feature for phenotyping.
      It is not a causal source label.
    - The default long-window baseline is retrospective because it uses a
      centered rolling window. It is appropriate for offline analysis, not
      real-time detection.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventParams:
    """Parameters for transparent rule-based PM2.5 event detection."""

    baseline_window: int = 360
    baseline_quantile: float = 0.25
    baseline_min_periods: int = 60
    threshold_k: float = 10.0
    min_duration_minutes: int = 5
    max_gap_minutes: float = 2.0


@dataclass(frozen=True)
class DeltaTParams:
    """Pre-specified temperature contrast windows."""

    pre_minutes: int = 30
    lag_minutes: int = 15


def _as_datetime(series: pd.Series) -> pd.Series:
    """Convert a timestamp column while preserving naive analysis semantics."""

    out = pd.to_datetime(series)
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_localize(None)
    return out


def harmonise_inputs(pm: pd.DataFrame, tmp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardise campaign and timestamp fields before joining PM and temperature."""

    pm = pm.copy()
    tmp = tmp.copy()

    pm["date"] = _as_datetime(pm["date"])
    tmp = tmp.rename(columns={"DateTime": "date"})
    tmp["date"] = _as_datetime(tmp["date"])

    # PM uses values such as C1/C2/C3, while temperature may use 1/2/3.
    tmp["CampaignID"] = "C" + tmp["CampaignID"].astype(int).astype(str)

    for frame in (pm, tmp):
        for col in ("HomeID", "CampaignID", "Room"):
            frame[col] = frame[col].astype(str)

    return pm, tmp


def load_inputs(pm_parquet: Path, tmp_parquet: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load slim parquet inputs produced by the R export script."""

    pm = pd.read_parquet(pm_parquet)
    tmp = pd.read_parquet(tmp_parquet)
    return harmonise_inputs(pm, tmp)


def subset_home_room(frame: pd.DataFrame, home: str, room: str) -> pd.DataFrame:
    """Return one home-room time series sorted by date."""

    return (
        frame[(frame["HomeID"] == home) & (frame["Room"] == room)]
        .sort_values("date")
        .reset_index(drop=True)
    )


def join_feasibility(pm_one: pd.DataFrame, tmp_one: pd.DataFrame, tolerances: Iterable[int] = (0, 60, 120)) -> pd.DataFrame:
    """Compare exact and near-time PM/TMP join rates for one home-room.

    A high exact rate with little improvement at +/-120 seconds suggests that
    missing joined data are true missingness, not a time-grid offset.
    """

    pm_one = pm_one.sort_values("date").reset_index(drop=True)
    tmp_one = tmp_one.sort_values("date").reset_index(drop=True)
    rows = []

    for seconds in tolerances:
        if seconds == 0:
            joined = pm_one.merge(tmp_one[["date", "TMP"]], on="date", how="left")
        else:
            joined = pd.merge_asof(
                pm_one,
                tmp_one[["date", "TMP"]],
                on="date",
                direction="nearest",
                tolerance=pd.Timedelta(seconds=seconds),
            )
        rows.append(
            {
                "tolerance_seconds": seconds,
                "pm_rows": len(joined),
                "joined_tmp_rows": int(joined["TMP"].notna().sum()),
                "joined_tmp_rate": float(joined["TMP"].notna().mean()),
                "pm_non_missing_rows": int(joined["pm25in"].notna().sum()),
                "pm_non_missing_rate": float(joined["pm25in"].notna().mean()),
            }
        )

    return pd.DataFrame(rows)


def add_long_window_baseline(frame: pd.DataFrame, params: EventParams = EventParams()) -> pd.DataFrame:
    """Add a centered long-window low-quantile baseline.

    This is the transparent baseline estimator selected during feasibility
    testing. Because the window is centered, it uses future observations and is
    therefore retrospective/offline.
    """

    out = frame.sort_values("date").copy()
    out["baseline_c"] = (
        out["pm25in"]
        .rolling(
            window=params.baseline_window,
            min_periods=params.baseline_min_periods,
            center=True,
        )
        .quantile(params.baseline_quantile)
    )
    return out


def detect_events(frame: pd.DataFrame, baseline_col: str = "baseline_c", params: EventParams = EventParams()) -> pd.DataFrame:
    """Detect PM2.5 events as sustained elevations above a local baseline."""

    required = {"date", "pm25in", baseline_col}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    d = frame.dropna(subset=["pm25in", baseline_col]).sort_values("date").reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(columns=["start", "end", "duration_min", "peak", "mean_pm", "n_points"])

    above = d["pm25in"] > d[baseline_col] + params.threshold_k
    time_gap = d["date"].diff().dt.total_seconds().div(60).fillna(0) > params.max_gap_minutes
    run_id = (above.ne(above.shift(fill_value=False)) | time_gap).cumsum()

    events = []
    for _, block in d[above].groupby(run_id[above]):
        start = block["date"].iloc[0]
        end = block["date"].iloc[-1]
        duration = (end - start).total_seconds() / 60 + 1
        if duration >= params.min_duration_minutes:
            events.append(
                {
                    "start": start,
                    "end": end,
                    "duration_min": duration,
                    "peak": float(block["pm25in"].max()),
                    "mean_pm": float(block["pm25in"].mean()),
                    "n_points": int(len(block)),
                }
            )

    return pd.DataFrame(events)


def merge_events_by_gap(events: pd.DataFrame, gap_minutes: int = 30) -> pd.DataFrame:
    """Merge nearby single-peak events for comparison with a coarser benchmark."""

    if events.empty:
        return events.copy()

    events = events.sort_values("start").reset_index(drop=True)
    merged = []
    current = events.iloc[0].to_dict()

    for _, row in events.iloc[1:].iterrows():
        gap = (row["start"] - current["end"]).total_seconds() / 60
        if gap <= gap_minutes:
            current["end"] = max(current["end"], row["end"])
            current["peak"] = max(current["peak"], row["peak"])
            current["duration_min"] = (current["end"] - current["start"]).total_seconds() / 60 + 1
            current["n_points"] += int(row.get("n_points", 0))
        else:
            merged.append(current)
            current = row.to_dict()

    merged.append(current)
    return pd.DataFrame(merged)


def event_overlaps(start: pd.Timestamp, end: pd.Timestamp, intervals: Iterable[tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
    """Return True if an interval overlaps any event interval."""

    return any(es <= end and ee >= start for es, ee in intervals)


def temperature_deltas(indexed_frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, params: DeltaTParams = DeltaTParams()) -> dict[str, float] | None:
    """Compute pre-specified Delta-T metrics for one event or matched window.

    D1_peak:
        max temperature during the event minus pre-event median temperature.
    D2_median:
        median temperature during the event minus pre-event median temperature.
        This is the primary, less spike-sensitive metric.
    D3_lagged:
        max temperature from event start through event end + lag window minus
        pre-event median temperature.
    """

    pre = indexed_frame.loc[
        start - pd.Timedelta(minutes=params.pre_minutes) : start - pd.Timedelta(minutes=1),
        "TMP",
    ]
    during = indexed_frame.loc[start:end, "TMP"]
    lagged = indexed_frame.loc[start : end + pd.Timedelta(minutes=params.lag_minutes), "TMP"]

    if pre.notna().sum() < 5 or during.notna().sum() < 3:
        return None

    baseline = pre.median()
    return {
        "D1_peak": float(during.max() - baseline),
        "D2_median": float(during.median() - baseline),
        "D3_lagged": float(lagged.max() - baseline),
    }


def match_non_event_window(
    indexed_frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    event_intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
    params: DeltaTParams = DeltaTParams(),
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Find one same-room matched non-event window near the event.

    The matched window is the same duration and must not overlap any detected
    event, including the pre-event and lag windows used for Delta-T metrics.
    The search is intentionally simple and transparent for feasibility work.
    """

    duration = end - start
    candidate_day_offsets = [0, -1, 1, -2, 2]
    candidate_minute_offsets = [-180, 180, -120, 120, -60, 60, -240, 240]

    for day_offset in candidate_day_offsets:
        for minute_offset in candidate_minute_offsets:
            cand_start = start + pd.Timedelta(days=day_offset, minutes=minute_offset)
            cand_end = cand_start + duration
            clean_start = cand_start - pd.Timedelta(minutes=params.pre_minutes)
            clean_end = cand_end + pd.Timedelta(minutes=params.lag_minutes)

            if event_overlaps(clean_start, clean_end, event_intervals):
                continue

            window = indexed_frame.loc[cand_start:cand_end, "TMP"]
            if window.notna().sum() >= 3:
                return cand_start, cand_end

    return None


def analyse_home_room(
    pm: pd.DataFrame,
    tmp: pd.DataFrame,
    home: str,
    room: str,
    event_params: EventParams = EventParams(),
    delta_params: DeltaTParams = DeltaTParams(),
    strong_peak: float = 25.0,
) -> dict[str, float]:
    """Run one bounded Layer 2 feasibility analysis for a home-room."""

    pm_one = subset_home_room(pm, home, room).dropna(subset=["pm25in"])
    tmp_one = subset_home_room(tmp, home, room)[["date", "TMP"]]
    joined = pm_one.merge(tmp_one, on="date", how="left").sort_values("date")
    joined = add_long_window_baseline(joined, event_params)

    events = detect_events(joined, "baseline_c", event_params)
    if events.empty:
        return {
            "home": home,
            "room": room,
            "n_events": 0,
            "matched_rate": np.nan,
            "D2_delta": np.nan,
            "pct_event_gt_matched_D2": np.nan,
            "spearman_peak_D2": np.nan,
            "spearman_peak_D1": np.nan,
        }

    indexed = joined.set_index("date").sort_index()
    intervals = list(zip(events["start"], events["end"]))
    rows = []

    for _, ev in events.iterrows():
        ev_delta = temperature_deltas(indexed, ev["start"], ev["end"], delta_params)
        if ev_delta is None:
            continue

        match = match_non_event_window(indexed, ev["start"], ev["end"], intervals, delta_params)
        if match is None:
            rows.append({**ev_delta, "matched": False, "peak": ev["peak"]})
            continue

        mt_delta = temperature_deltas(indexed, match[0], match[1], delta_params)
        if mt_delta is None:
            rows.append({**ev_delta, "matched": False, "peak": ev["peak"]})
            continue

        rows.append(
            {
                "peak": ev["peak"],
                "matched": True,
                "event_D1": ev_delta["D1_peak"],
                "event_D2": ev_delta["D2_median"],
                "event_D3": ev_delta["D3_lagged"],
                "matched_D1": mt_delta["D1_peak"],
                "matched_D2": mt_delta["D2_median"],
                "matched_D3": mt_delta["D3_lagged"],
            }
        )

    delta_df = pd.DataFrame(rows)
    matched = delta_df[delta_df.get("matched", False) == True].copy()

    if matched.empty:
        matched_rate = 0.0
        d2_delta = np.nan
        pct_gt = np.nan
    else:
        matched_rate = len(matched) / len(events)
        d2_delta = matched["event_D2"].median() - matched["matched_D2"].median()
        pct_gt = (matched["event_D2"] > matched["matched_D2"]).mean() * 100

    valid_event = delta_df.dropna(subset=["peak"])
    return {
        "home": home,
        "room": room,
        "n_events": int(len(events)),
        "n_strong_events": int((events["peak"] >= strong_peak).sum()),
        "matched_rate": float(matched_rate),
        "D2_delta": float(d2_delta) if pd.notna(d2_delta) else np.nan,
        "pct_event_gt_matched_D2": float(pct_gt) if pd.notna(pct_gt) else np.nan,
        "spearman_peak_D2": float(valid_event["peak"].corr(valid_event.get("event_D2"), method="spearman"))
        if "event_D2" in valid_event
        else np.nan,
        "spearman_peak_D1": float(valid_event["peak"].corr(valid_event.get("event_D1"), method="spearman"))
        if "event_D1" in valid_event
        else np.nan,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Layer 2 feasibility analysis for one home-room.")
    parser.add_argument("--pm-parquet", required=True, type=Path)
    parser.add_argument("--tmp-parquet", required=True, type=Path)
    parser.add_argument("--home", required=True, help="Home identifier in the private data.")
    parser.add_argument("--room", required=True, help="Room name, e.g. Kitchen, Bedroom, or Lounge.")
    parser.add_argument("--threshold-k", type=float, default=10.0)
    parser.add_argument("--min-duration", type=int, default=5)
    parser.add_argument("--strong-peak", type=float, default=25.0)
    parser.add_argument("--out-csv", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pm, tmp = load_inputs(args.pm_parquet, args.tmp_parquet)

    pm_one = subset_home_room(pm, args.home, args.room)
    tmp_one = subset_home_room(tmp, args.home, args.room)
    print("Join feasibility:")
    print(join_feasibility(pm_one, tmp_one).to_string(index=False))

    event_params = EventParams(threshold_k=args.threshold_k, min_duration_minutes=args.min_duration)
    summary = analyse_home_room(
        pm,
        tmp,
        home=args.home,
        room=args.room,
        event_params=event_params,
        strong_peak=args.strong_peak,
    )

    summary_df = pd.DataFrame([summary])
    print("\nLayer 2 feasibility summary:")
    print(summary_df.to_string(index=False))

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.out_csv, index=False)
        print(f"\nWrote summary CSV: {args.out_csv}")


if __name__ == "__main__":
    main()
