
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data_shift/raw"
OUTPUT_DIR = BASE_DIR / "data_shift/processed"
OUTPUT_DIR.mkdir(exist_ok=True)

# Telemetry file splits
TRAIN_FILES = [
    "telemetry_2026-01-01_2026-01-10.parquet",
    "telemetry_2026-01-11_2026-01-20.parquet",
    "telemetry_2026-02-01_2026-02-10.parquet",
    "telemetry_2026-02-11_2026-02-20.parquet",
]
TEST_FILES = [
    "telemetry_2026-01-21_2026-01-31.parquet",
    "telemetry_2026-02-21_2026-02-28.parquet",
    "telemetry_2026-03-01_2026-03-11.parquet",
    "telemetry_2026-03-12_2026-03-20.parquet",
]
MARCH_FILES = [
    "telemetry_2026-03-01_2026-03-11.parquet",
    "telemetry_2026-03-12_2026-03-20.parquet",
]

TARGET_COLS = [
    "fuel_volume", "prod_hr_dpr", "idle_hr_dpr", "maint_hr_dpr",
    "bd_hr_dpr", "hmr_dpr", "km_dpr", "tonnage",
]

SPEED_MOVING_THRESH = 2.0
DUMP_VOLTAGE_THRESH = 2.5
DT_MAX_SECONDS = 300
RANDOM_STATE = 42

TRANSFORMER = pyproj.Transformer.from_crs(
    "epsg:4326", "epsg:32645", always_xy=True
)

LGBM_PARAMS = {
    "n_estimators": 2000,
    "learning_rate": 0.015,
    "num_leaves": 63,
    "min_child_samples": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
    "max_depth": 8,
    "objective": "regression",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}

XGB_PARAMS = {
    "n_estimators": 1500,
    "learning_rate": 0.02,
    "max_depth": 7,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": 0,
}


# ──────────────────────────────────────────────────────────────────────
# 2. OPERATIONAL DAY & SHIFT
# ──────────────────────────────────────────────────────────────────────

def assign_operational_day(ts_series):
    shifted = pd.to_datetime(ts_series) - pd.Timedelta(hours=22)
    if shifted.dt.tz is not None:
        shifted = shifted.dt.tz_localize(None)
    return shifted.dt.normalize()


def assign_shift(ts_series):
    """C: 22:00-05:59, A: 06:00-13:59, B: 14:00-21:59"""
    hour = pd.to_datetime(ts_series)
    if hour.dt.tz is not None:
        hour = hour.dt.tz_localize(None)
    h = hour.dt.hour
    return pd.Series(
        np.where(h < 6, "C", np.where(h < 14, "A", np.where(h < 22, "B", "C"))),
        index=ts_series.index,
    )


# ──────────────────────────────────────────────────────────────────────
# 3. HELPERS
# ──────────────────────────────────────────────────────────────────────

def _q90(s): return s.quantile(0.9)
def _q10(s): return s.quantile(0.1)
def _iqr(s): return s.quantile(0.75) - s.quantile(0.25)
def _mode(s):
    m = s.dropna().mode()
    return m.iloc[0] if not m.empty else np.nan
def _rng(s): return s.max() - s.min() if len(s) else 0
def _safe_div(a, b, fill=0.0):
    return np.where(b != 0, a / b, fill)


# ──────────────────────────────────────────────────────────────────────
# 4. LOAD TRAINING TARGETS
# ──────────────────────────────────────────────────────────────────────

def load_summary_targets():
    """
    Load DPR summary CSVs which contain clean shift-level ground truth.
    Columns: vehicle, mine, date, shift, initlev, endlev, arefill, runhrs, acons, lph
    acons = actual fuel consumption (initlev + arefill - endlev)
    """
    frames = []
    for f in ["smry_jan_train_ordered.csv", "smry_feb_train_ordered.csv"]:
        path = DATA_DIR / f
        if path.exists():
            df = pd.read_csv(path)
            frames.append(df)
    if not frames:
        return None
    smry = pd.concat(frames, ignore_index=True)
    smry["date"] = pd.to_datetime(smry["date"]).dt.normalize()
    # acons is the fuel consumption target
    smry = smry.rename(columns={
        "acons": "fuel_volume_smry",
        "runhrs": "runhrs_smry",
        "lph": "lph_smry",
        "initlev": "initlev_smry",
        "endlev": "endlev_smry",
        "arefill": "arefill_smry",
    })
    return smry


# ──────────────────────────────────────────────────────────────────────
# 5. CYCLE SEGMENTATION
# ──────────────────────────────────────────────────────────────────────

def learn_dump_patterns():
    print("  Learning dump patterns from March data ...")
    frames = []
    cols = ["vehicle", "ts", "speed", "altitude", "angle", "analog_input_1", "ignition"]
    for fname in MARCH_FILES:
        path = DATA_DIR / fname
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=cols)
        df = df[df["vehicle"].str.startswith("Dump")].copy()
        frames.append(df)
    if not frames:
        return None

    march = pd.concat(frames, ignore_index=True).sort_values(["vehicle", "ts"])
    march["ts"] = pd.to_datetime(march["ts"])
    march["is_dump"] = (march["analog_input_1"] > DUMP_VOLTAGE_THRESH).astype(int)

    vg = march.groupby("vehicle", sort=False)
    march["alt_std_10"] = vg["altitude"].transform(lambda s: s.rolling(10, min_periods=1).std())
    march["speed_std_10"] = vg["speed"].transform(lambda s: s.rolling(10, min_periods=1).std())
    march["heading_delta"] = vg["angle"].diff().abs().clip(0, 180).fillna(0)
    march["is_stopped"] = (march["speed"] < SPEED_MOVING_THRESH).astype(int)

    dump_rows = march[march["is_dump"] == 1]
    non_dump_rows = march[march["is_dump"] == 0].sample(
        n=min(len(dump_rows) * 3, len(march[march["is_dump"] == 0])),
        random_state=RANDOM_STATE,
    )
    train = pd.concat([dump_rows, non_dump_rows], ignore_index=True)

    feat_cols = ["speed", "altitude", "alt_std_10", "speed_std_10", "heading_delta", "is_stopped"]
    X = train[feat_cols].fillna(0).values
    y = train["is_dump"].values

    clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1, random_state=RANDOM_STATE,
    )
    clf.fit(X, y)
    print(f"  Accuracy: {(clf.predict(X) == y).mean():.3f}  |  Events: {len(dump_rows)}")
    clf._feature_names = feat_cols
    return clf


def infer_cycles(df, clf, has_switch):
    if has_switch and "analog_input_1" in df.columns:
        return (df["analog_input_1"] > DUMP_VOLTAGE_THRESH).astype(int)
    if clf is None:
        is_stopped = (df["speed"] < SPEED_MOVING_THRESH).astype(int)
        stop_event = (is_stopped.diff() == 1).fillna(False).astype(int)
        mean_alt = df.groupby("vehicle", sort=False)["altitude"].transform("mean")
        return (stop_event & (df["altitude"] > mean_alt)).astype(int)

    feat_cols = clf._feature_names
    vg = df.groupby("vehicle", sort=False)
    feat = pd.DataFrame(index=df.index)
    feat["speed"] = df["speed"].values
    feat["altitude"] = df["altitude"].values
    feat["alt_std_10"] = vg["altitude"].transform(lambda s: s.rolling(10, min_periods=1).std()).values
    feat["speed_std_10"] = vg["speed"].transform(lambda s: s.rolling(10, min_periods=1).std()).values
    feat["heading_delta"] = vg["angle"].diff().abs().clip(0, 180).fillna(0).values
    feat["is_stopped"] = (df["speed"] < SPEED_MOVING_THRESH).astype(int).values
    X = feat[feat_cols].fillna(0).values
    return pd.Series(clf.predict(X), index=df.index, dtype=int)


# ──────────────────────────────────────────────────────────────────────
# 6. TELEMETRY PROCESSING & SHIFT-LEVEL AGGREGATION
# ──────────────────────────────────────────────────────────────────────

def process_telemetry_files(file_list, is_train, dump_clf=None):
    base_cols = [
        "vehicle", "ts", "latitude", "longitude", "altitude", "speed",
        "ignition", "angle", "satellites", "gnss_pdop", "gnss_hdop",
        "external_voltage", "disthav", "cumdist", "analog_input_1",
        "axis_x", "axis_y", "axis_z",
        "operator_id", "total_trip", "rain_loss", "dense_fog",
        "shift_dpr", "date_dpr", "mine_anon", "fuel_volume",
    ]
    dpr_cols = [
        "prod_hr_dpr", "idle_hr_dpr", "maint_hr_dpr",
        "bd_hr_dpr", "hmr_dpr", "km_dpr", "tonnage",
    ]
    if is_train:
        base_cols.extend(dpr_cols)

    all_shift = []

    for fname in file_list:
        path = DATA_DIR / fname
        if not path.exists():
            print(f"  [WARN] {fname} not found")
            continue
        print(f"  Processing {fname} ...")

        import pyarrow.parquet as pq
        available = pq.read_schema(path).names
        load_cols = [c for c in base_cols if c in available]
        df = pd.read_parquet(path, columns=load_cols)
        df = df[df["vehicle"].str.startswith("Dump")].copy()
        if df.empty:
            continue

        df["ts"] = pd.to_datetime(df["ts"])
        df = df.sort_values(["vehicle", "ts"]).reset_index(drop=True)

        df["op_day"] = assign_operational_day(df["ts"])
        df["shift"] = assign_shift(df["ts"])
        df["x_utm"], df["y_utm"] = TRANSFORMER.transform(
            df["longitude"].values, df["latitude"].values
        )

        # Cycle segmentation
        has_switch = "analog_input_1" in df.columns and (df["analog_input_1"] > DUMP_VOLTAGE_THRESH).any()
        df["dump_event"] = infer_cycles(df, dump_clf, has_switch)

        # Kinematic features
        vg = df.groupby("vehicle", sort=False)
        df["alt_diff"] = vg["altitude"].diff().fillna(0.0)
        dt_sec = vg["ts"].diff().dt.total_seconds()
        dt_sec = dt_sec.where((dt_sec > 0) & (dt_sec <= DT_MAX_SECONDS))

        speed_diff = vg["speed"].diff()
        df["accel_ms2"] = ((speed_diff / 3.6) / dt_sec).clip(-5, 5)
        prev_angle = vg["angle"].shift(1)
        df["heading_delta"] = ((df["angle"] - prev_angle + 180) % 360 - 180).abs().where(
            df["speed"] >= SPEED_MOVING_THRESH
        )
        df["positive_lift"] = np.where(
            (df["alt_diff"] > 0) & (df["speed"] > SPEED_MOVING_THRESH), df["alt_diff"], 0.0
        )
        df["negative_descent"] = np.where(
            (df["alt_diff"] < 0) & (df["speed"] > SPEED_MOVING_THRESH), -df["alt_diff"], 0.0
        )
        df["gradient"] = _safe_div(df["alt_diff"].values, df["disthav"].replace(0, np.nan).values)

        df["is_moving"] = (df["speed"] >= SPEED_MOVING_THRESH).astype(int)
        df["is_stopped"] = 1 - df["is_moving"]
        df["is_idle"] = ((df["speed"] < SPEED_MOVING_THRESH) & (df["ignition"] == 1)).astype(int)
        df["stopped_off"] = ((df["speed"] < SPEED_MOVING_THRESH) & (df["ignition"] == 0)).astype(int)
        df["stop_event"] = ((df["is_stopped"] == 1) & (vg["is_stopped"].shift(1) == 0)).astype(int)
        df["speed_moving"] = df["speed"].where(df["speed"] >= SPEED_MOVING_THRESH)
        df["accel_abs"] = df["accel_ms2"].abs()

        # Vibration
        ax_x = df["axis_x"].values if "axis_x" in df.columns else np.zeros(len(df))
        ax_y = df["axis_y"].values if "axis_y" in df.columns else np.zeros(len(df))
        ax_z = df["axis_z"].values if "axis_z" in df.columns else np.zeros(len(df))
        df["vibration"] = np.sqrt(ax_x**2 + ax_y**2 + ax_z**2)

        # Time-weighted
        df["dt_sec"] = dt_sec.fillna(0)
        df["idle_seconds"] = df["is_idle"] * df["dt_sec"]
        df["moving_seconds"] = df["is_moving"] * df["dt_sec"]
        df["engine_seconds"] = (df["ignition"] == 1).astype(int) * df["dt_sec"]
        df["stopped_off_seconds"] = df["stopped_off"] * df["dt_sec"]

        # Speed bins
        df["speed_0_10"] = ((df["speed"] >= 0) & (df["speed"] < 10)).astype(int) * df["dt_sec"]
        df["speed_10_20"] = ((df["speed"] >= 10) & (df["speed"] < 20)).astype(int) * df["dt_sec"]
        df["speed_20_30"] = ((df["speed"] >= 20) & (df["speed"] < 30)).astype(int) * df["dt_sec"]
        df["speed_30_plus"] = (df["speed"] >= 30).astype(int) * df["dt_sec"]

        # Fuel level change per vehicle-shift
        if "fuel_volume" in df.columns:
            df["fuel_level"] = df["fuel_volume"]
        else:
            df["fuel_level"] = np.nan

        # ── SHIFT-LEVEL AGGREGATION ────────────────────────────────
        agg = {
            # Distance
            "total_dist_km": ("disthav", lambda s: s.sum() / 1000.0),
            "cumdist_delta": ("cumdist", lambda s: (s.iloc[-1] - s.iloc[0]) / 1000.0 if len(s) > 0 else 0),
            # Elevation
            "total_lift_m": ("positive_lift", "sum"),
            "total_descent_m": ("negative_descent", "sum"),
            "alt_std": ("altitude", "std"),
            "alt_range": ("altitude", _rng),
            "alt_mean": ("altitude", "mean"),
            "gradient_mean": ("gradient", "mean"),
            "gradient_std": ("gradient", "std"),
            "gradient_q90": ("gradient", _q90),
            # Cycles & stops
            "stop_count": ("stop_event", "sum"),
            "dump_count": ("dump_event", "sum"),
            # Time durations (hours)
            "engine_hours": ("engine_seconds", lambda s: s.sum() / 3600.0),
            "idle_hours": ("idle_seconds", lambda s: s.sum() / 3600.0),
            "moving_hours": ("moving_seconds", lambda s: s.sum() / 3600.0),
            "stopped_off_hours": ("stopped_off_seconds", lambda s: s.sum() / 3600.0),
            "obs_count": ("speed", "count"),
            # Speed distributions
            "speed_mean": ("speed_moving", "mean"),
            "speed_median": ("speed_moving", "median"),
            "speed_q90": ("speed_moving", _q90),
            "speed_q10": ("speed_moving", _q10),
            "speed_max": ("speed_moving", "max"),
            "speed_std": ("speed_moving", "std"),
            "speed_iqr": ("speed_moving", _iqr),
            # All speed stats (including stopped)
            "speed_all_mean": ("speed", "mean"),
            "speed_all_std": ("speed", "std"),
            # Acceleration
            "accel_mean": ("accel_abs", "mean"),
            "accel_q90": ("accel_abs", _q90),
            "accel_std": ("accel_abs", "std"),
            "accel_max": ("accel_abs", "max"),
            # Heading
            "heading_mean": ("heading_delta", "mean"),
            "heading_q90": ("heading_delta", _q90),
            "heading_std": ("heading_delta", "std"),
            # Signal quality
            "sat_mean": ("satellites", "mean"),
            "pdop_mean": ("gnss_pdop", "mean"),
            "hdop_mean": ("gnss_hdop", "mean"),
            # External voltage
            "voltage_mean": ("external_voltage", "mean"),
            "voltage_std": ("external_voltage", "std"),
            # Vibration
            "vib_mean": ("vibration", "mean"),
            "vib_std": ("vibration", "std"),
            "vib_max": ("vibration", "max"),
            # Operator
            "op_mode": ("operator_id", _mode),
            "op_nunique": ("operator_id", "nunique"),
            # Reported trips
            "reported_trips": ("total_trip", "max"),
            "rain": ("rain_loss", "max"),
            "fog": ("dense_fog", "max"),
            # Spatial
            "x_first": ("x_utm", "first"),
            "x_last": ("x_utm", "last"),
            "y_first": ("y_utm", "first"),
            "y_last": ("y_utm", "last"),
            "x_span": ("x_utm", _rng),
            "y_span": ("y_utm", _rng),
            # Timestamps
            "ts_first": ("ts", "first"),
            "ts_last": ("ts", "last"),
            # Speed bins (seconds spent in each bin)
            "time_0_10": ("speed_0_10", "sum"),
            "time_10_20": ("speed_10_20", "sum"),
            "time_20_30": ("speed_20_30", "sum"),
            "time_30_plus": ("speed_30_plus", "sum"),
            # Fuel level
            "fuel_level_first": ("fuel_level", "first"),
            "fuel_level_last": ("fuel_level", "last"),
        }
        if "mine_anon" in df.columns:
            agg["mine_mode"] = ("mine_anon", _mode)

        shift_data = df.groupby(["vehicle", "op_day", "shift"]).agg(**agg).reset_index()

        # --- DPR targets from telemetry (train only) ---
        if is_train:
            dpr_unique = (
                df[["vehicle", "date_dpr", "shift_dpr"] + dpr_cols]
                .drop_duplicates(subset=["vehicle", "date_dpr", "shift_dpr"])
            )
            dpr_unique["date_dpr"] = pd.to_datetime(dpr_unique["date_dpr"])
            if dpr_unique["date_dpr"].dt.tz is not None:
                dpr_unique["date_dpr"] = dpr_unique["date_dpr"].dt.tz_localize(None)
            dpr_unique["date_dpr"] = dpr_unique["date_dpr"].dt.normalize()

            dpr_unique = dpr_unique.rename(columns={
                t: f"{t}_target" for t in dpr_cols
            })
            shift_data = shift_data.merge(
                dpr_unique,
                left_on=["vehicle", "op_day", "shift"],
                right_on=["vehicle", "date_dpr", "shift_dpr"],
                how="left",
            ).drop(columns=["date_dpr", "shift_dpr"], errors="ignore")

            target_caps = {
                "prod_hr_dpr_target": (0, 10),
                "idle_hr_dpr_target": (0, 10),
                "maint_hr_dpr_target": (0, 10),
                "bd_hr_dpr_target": (0, 10),
                "hmr_dpr_target": (0, 10),
                "km_dpr_target": (0, 500),
                "tonnage_target": (0, 5000),
            }
            for tcol, (lo, hi) in target_caps.items():
                if tcol in shift_data.columns:
                    mask = (shift_data[tcol] < lo) | (shift_data[tcol] > hi)
                    shift_data.loc[mask, tcol] = np.nan

        all_shift.append(shift_data)

    result = (
        pd.concat(all_shift, ignore_index=True)
        .drop_duplicates(subset=["vehicle", "op_day", "shift"])
        .sort_values(["vehicle", "op_day", "shift"])
        .reset_index(drop=True)
    )

    # ── Derived features ───────────────────────────────────────────
    r = result
    r["shift_hours"] = (r["ts_last"] - r["ts_first"]).dt.total_seconds() / 3600.0
    r["idle_ratio"] = _safe_div(r["idle_hours"], r["engine_hours"])
    r["moving_ratio"] = _safe_div(r["moving_hours"], r["engine_hours"])
    r["stopped_off_ratio"] = _safe_div(r["stopped_off_hours"], r["engine_hours"])
    r["dist_per_trip"] = _safe_div(r["total_dist_km"], r["dump_count"])
    r["hours_per_km"] = _safe_div(r["engine_hours"], r["total_dist_km"])
    r["lift_per_km"] = _safe_div(r["total_lift_m"], r["total_dist_km"])
    r["descent_per_km"] = _safe_div(r["total_descent_m"], r["total_dist_km"])
    r["stop_per_km"] = _safe_div(r["stop_count"], r["total_dist_km"])
    r["net_disp_km"] = np.sqrt((r["x_last"] - r["x_first"])**2 + (r["y_last"] - r["y_first"])**2) / 1000.0
    r["route_efficiency"] = _safe_div(r["net_disp_km"], r["total_dist_km"])
    r["spatial_span"] = np.sqrt(r["x_span"]**2 + r["y_span"]**2) / 1000.0
    r["route_density"] = _safe_div(r["total_dist_km"], r["spatial_span"])
    r["cumdist_ratio"] = _safe_div(r["total_dist_km"], r["cumdist_delta"])
    r["trip_gap"] = r["reported_trips"] - r["dump_count"]
    r["lift_descent_ratio"] = _safe_div(r["total_lift_m"], r["total_descent_m"])

    # Fuel level delta
    r["fuel_delta"] = r["fuel_level_first"] - r["fuel_level_last"]
    r["fuel_delta"] = r["fuel_delta"].clip(lower=0).fillna(0)

    # Time distribution ratios
    total_time = r["time_0_10"] + r["time_10_20"] + r["time_20_30"] + r["time_30_plus"]
    r["frac_0_10"] = _safe_div(r["time_0_10"], total_time)
    r["frac_10_20"] = _safe_div(r["time_10_20"], total_time)
    r["frac_20_30"] = _safe_div(r["time_20_30"], total_time)
    r["frac_30_plus"] = _safe_div(r["time_30_plus"], total_time)

    # Calendar
    r["dayofweek"] = r["op_day"].dt.dayofweek
    r["is_weekend"] = r["dayofweek"].isin([5, 6]).astype(int)
    r["month"] = r["op_day"].dt.month
    r["dayofmonth"] = r["op_day"].dt.day
    r["shift_num"] = r["shift"].map({"C": 0, "A": 1, "B": 2}).fillna(-1).astype(int)
    r["vehicle_shift_idx"] = r.groupby("vehicle").cumcount()

    # Clean up
    drop = ["x_first", "x_last", "y_first", "y_last", "x_span", "y_span",
            "ts_first", "ts_last", "fuel_level_first", "fuel_level_last"]
    result = r.drop(columns=[c for c in drop if c in r.columns])

    protected = {"vehicle", "op_day", "shift", "mine_mode"}
    target_names = {c for c in result.columns if c.endswith("_target")}
    num_cols = [c for c in result.columns if c not in protected and c not in target_names]
    result[num_cols] = result[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return result


# ──────────────────────────────────────────────────────────────────────
# 7. LAG & ROLLING FEATURES
# ──────────────────────────────────────────────────────────────────────

HISTORY_COLS = [
    "total_dist_km", "engine_hours", "dump_count", "idle_ratio",
    "speed_mean", "speed_q90", "route_efficiency", "moving_ratio",
    "total_lift_m", "stop_per_km", "fuel_delta",
]


def add_lag_features(train_df, test_df):
    target_cols = [c for c in train_df.columns if c.endswith("_target")]
    test_m = test_df.copy()
    for tc in target_cols:
        if tc not in test_m.columns:
            test_m[tc] = np.nan

    combined = pd.concat(
        [train_df.assign(_s="train"), test_m.assign(_s="test")],
        ignore_index=True, sort=False,
    ).sort_values(["vehicle", "op_day", "shift"]).reset_index(drop=True)

    vg = combined.groupby("vehicle", group_keys=False)
    for col in HISTORY_COLS:
        if col not in combined.columns:
            continue
        s1 = vg[col].shift(1)
        combined[f"{col}_lag1"] = s1
        combined[f"{col}_lag2"] = vg[col].shift(2)
        combined[f"{col}_lag3"] = vg[col].shift(3)
        combined[f"{col}_roll3"] = s1.rolling(3, min_periods=1).mean()
        combined[f"{col}_roll5"] = s1.rolling(5, min_periods=1).mean()
        combined[f"{col}_roll_std3"] = s1.rolling(3, min_periods=1).std()

    lag_cols = [c for c in combined.columns if any(
        c.endswith(s) for s in ("_lag1", "_lag2", "_lag3", "_roll3", "_roll5", "_roll_std3")
    )]
    combined[lag_cols] = combined[lag_cols].fillna(0.0)

    tr = combined[combined["_s"] == "train"].drop(columns=["_s"]).reset_index(drop=True)
    te = combined[combined["_s"] == "test"].drop(columns=["_s"]).reset_index(drop=True)
    for tc in target_cols:
        if tc in te.columns:
            te = te.drop(columns=[tc])
    return tr, te


# ──────────────────────────────────────────────────────────────────────
# 8. MERGE SUMMARY TARGETS
# ──────────────────────────────────────────────────────────────────────

def merge_summary_targets(train_df, smry):
    """Merge clean fuel consumption data from summary CSVs."""
    if smry is None:
        return train_df

    merged = train_df.merge(
        smry[["vehicle", "date", "shift", "fuel_volume_smry",
              "runhrs_smry", "lph_smry", "initlev_smry", "endlev_smry", "arefill_smry"]],
        left_on=["vehicle", "op_day", "shift"],
        right_on=["vehicle", "date", "shift"],
        how="left",
    ).drop(columns=["date"], errors="ignore")

    # Use summary acons as the definitive fuel target
    has_smry = merged["fuel_volume_smry"].notna()
    print(f"  Summary match: {has_smry.sum()} / {len(merged)} rows")

    # Replace fuel target with summary data where available
    merged["fuel_volume_target"] = merged["fuel_volume_smry"]

    return merged


# ──────────────────────────────────────────────────────────────────────
# 9. MODEL MATRIX PREPARATION
# ──────────────────────────────────────────────────────────────────────

def prepare_matrices(train_df, test_df, target_names):
    targets = {}
    for tc in target_names:
        if tc in train_df.columns:
            targets[tc] = train_df[tc].to_numpy().astype(float)

    drop_cols = (
        ["op_day", "shift"]
        + list(target_names)
        + [c for c in train_df.columns if c.endswith("_target")]
        + [c for c in train_df.columns if c.endswith("_smry")]
    )
    train_feat = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns]).copy()
    test_feat = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns]).copy()

    cat_cols = ["vehicle", "mine_mode", "op_mode"]
    for col in cat_cols:
        if col in train_feat.columns:
            train_feat[col] = train_feat[col].astype(str)
        if col in test_feat.columns:
            test_feat[col] = test_feat[col].astype(str)

    combined = pd.concat(
        [train_feat.assign(_s="train"), test_feat.assign(_s="test")],
        ignore_index=True,
    )
    existing_cat = [c for c in cat_cols if c in combined.columns]
    combined = pd.get_dummies(combined, columns=existing_cat, dummy_na=False)
    combined = combined.sort_index(axis=1)

    X_tr = combined[combined["_s"] == "train"].drop(columns=["_s"]).reset_index(drop=True)
    X_te = combined[combined["_s"] == "test"].drop(columns=["_s"]).reset_index(drop=True)
    return X_tr, X_te, targets


# ──────────────────────────────────────────────────────────────────────
# 10. BLOCK TIME-SERIES CV
# ──────────────────────────────────────────────────────────────────────

def block_cv(X, targets, days):
    folds = [
        (pd.Timestamp("2026-01-19"), pd.Timestamp("2026-01-20")),
        (pd.Timestamp("2026-02-19"), pd.Timestamp("2026-02-20")),
    ]
    results = {}
    for tname, y in targets.items():
        fold_metrics = []
        for fi, (train_end, val_start) in enumerate(folds, 1):
            train_mask = (days <= train_end).to_numpy()
            val_mask = (days >= val_start).to_numpy()
            valid_tr = train_mask & ~np.isnan(y)
            valid_val = val_mask & ~np.isnan(y)
            if valid_tr.sum() == 0 or valid_val.sum() == 0:
                continue
            model = LGBMRegressor(**LGBM_PARAMS)
            model.fit(X.loc[valid_tr], y[valid_tr])
            preds = np.clip(model.predict(X.loc[valid_val]), 0, None)
            rmse = mean_squared_error(y[valid_val], preds) ** 0.5
            mae = mean_absolute_error(y[valid_val], preds)
            fold_metrics.append({"fold": fi, "rmse": float(rmse), "mae": float(mae)})

        avg_rmse = np.mean([f["rmse"] for f in fold_metrics]) if fold_metrics else float("nan")
        avg_mae = np.mean([f["mae"] for f in fold_metrics]) if fold_metrics else float("nan")
        results[tname] = {"folds": fold_metrics, "avg_rmse": avg_rmse, "avg_mae": avg_mae}
    return results


# ──────────────────────────────────────────────────────────────────────
# 11. ENSEMBLE TRAINING
# ──────────────────────────────────────────────────────────────────────

def train_ensemble(X_train, targets):
    """Train LightGBM + XGBoost ensemble per target."""
    models = {}
    for tname, y in targets.items():
        valid = ~np.isnan(y)
        if valid.sum() < 10:
            print(f"  [SKIP] {tname}: {valid.sum()} samples")
            continue
        print(f"  Training {tname} ({valid.sum()} samples) ...")

        lgb = LGBMRegressor(**LGBM_PARAMS)
        lgb.fit(X_train.loc[valid], y[valid])

        if HAS_XGB:
            xgb = XGBRegressor(**XGB_PARAMS)
            xgb.fit(X_train.loc[valid], y[valid])
            models[tname] = {"lgb": lgb, "xgb": xgb}
        else:
            models[tname] = {"lgb": lgb}
    return models


def ensemble_predict(models, X):
    """Average prediction from LightGBM + XGBoost."""
    pred_lgb = models["lgb"].predict(X)
    if "xgb" in models:
        pred_xgb = models["xgb"].predict(X)
        return (pred_lgb * 0.5 + pred_xgb * 0.5)
    return pred_lgb


# ──────────────────────────────────────────────────────────────────────
# 12. SUBMISSION
# ──────────────────────────────────────────────────────────────────────

def generate_submission(test_df, X_test, models, target_map):
    preds_df = test_df[["vehicle", "op_day", "shift"]].copy()
    for sub_name, tcol in target_map.items():
        if tcol in models:
            pred = ensemble_predict(models[tcol], X_test)
            preds_df[sub_name] = np.clip(pred, 0, None)
        else:
            preds_df[sub_name] = 0.0

    id_map = pd.read_csv(DATA_DIR / "id_mapping_new.csv")
    id_map["date"] = pd.to_datetime(id_map["date"]).dt.normalize()

    sub = id_map.merge(
        preds_df,
        left_on=["vehicle", "date", "shift"],
        right_on=["vehicle", "op_day", "shift"],
        how="left",
    )

    for t in TARGET_COLS:
        if t not in sub.columns:
            sub[t] = 0.0
        sub[t] = sub[t].fillna(0.0)

    return sub


def save_importance(models, columns):
    rows = []
    for tname, m in models.items():
        imp = m["lgb"].feature_importances_
        for feat, val in zip(columns, imp):
            rows.append({"target": tname, "feature": feat, "importance": val})
    if rows:
        pd.DataFrame(rows).sort_values(
            ["target", "importance"], ascending=[True, False]
        ).to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)


# ──────────────────────────────────────────────────────────────────────
# 13. MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  HaulMark — Optimized Shift-Level Pipeline")
    print("=" * 70)

    # 1. Summary targets
    print("[1] Loading summary targets ...")
    smry = load_summary_targets()
    if smry is not None:
        print(f"  {len(smry)} summary rows loaded")

    # 2. Dump classifier
    print("[2] Cycle segmentation ...")
    dump_clf = learn_dump_patterns()

    # 3. Train features
    print("[3] Train features ...")
    train_df = process_telemetry_files(TRAIN_FILES, is_train=True, dump_clf=dump_clf)
    print(f"  {len(train_df)} shift rows")

    # 4. Merge summary targets
    print("[4] Merging summary targets ...")
    train_df = merge_summary_targets(train_df, smry)

    # 5. Test features
    print("[5] Test features ...")
    test_df = process_telemetry_files(TEST_FILES, is_train=False, dump_clf=dump_clf)
    print(f"  {len(test_df)} shift rows")

    # 6. Lag features
    print("[6] Lag & rolling features ...")
    train_df, test_df = add_lag_features(train_df, test_df)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Target mapping: submission_col -> internal target name
    target_map = {
        "fuel_volume": "fuel_volume_target",
        "prod_hr_dpr": "prod_hr_dpr_target",
        "idle_hr_dpr": "idle_hr_dpr_target",
        "maint_hr_dpr": "maint_hr_dpr_target",
        "bd_hr_dpr": "bd_hr_dpr_target",
        "hmr_dpr": "hmr_dpr_target",
        "km_dpr": "km_dpr_target",
        "tonnage": "tonnage_target",
    }
    avail = [tc for tc in target_map.values() if tc in train_df.columns]
    print(f"  Targets: {len(avail)}")

    # 7. Model matrices
    X_train, X_test, targets = prepare_matrices(train_df, test_df, avail)
    print(f"  Features: {X_train.shape[1]}")

    # 8. Block CV
    print("[7] Block CV ...")
    days = train_df["op_day"].reset_index(drop=True)
    cv = block_cv(X_train, targets, days)

    total_rmse = 0.0
    print("\n  ┌────────────────────┬──────────┬──────────┐")
    print("  │ Target             │ RMSE     │ MAE      │")
    print("  ├────────────────────┼──────────┼──────────┤")
    for tn, res in cv.items():
        clean = tn.replace("_target", "")
        print(f"  │ {clean:<18} │ {res['avg_rmse']:>8.3f} │ {res['avg_mae']:>8.3f} │")
        total_rmse += res["avg_rmse"]
    print("  └────────────────────┴──────────┴──────────┘")
    print(f"  Total RMSE sum: {total_rmse:.3f}\n")

    # 9. Train ensemble
    print("[8] Training ensemble ...")
    models = train_ensemble(X_train, targets)
    save_importance(models, X_train.columns)

    # 10. Generate submission
    print("[9] Generating submission ...")
    sub = generate_submission(test_df, X_test, models, target_map)

    out = OUTPUT_DIR / "submission.csv"
    sub[["id"] + TARGET_COLS].to_csv(out, index=False)
    print(f"\n  ✓ Submission: {out}  ({len(sub)} rows)")

    sub[["id", "fuel_volume"]].to_csv(OUTPUT_DIR / "submission_fuel_only.csv", index=False)

    # Metrics
    (OUTPUT_DIR / "cv_metrics.json").write_text(
        json.dumps(cv, indent=2, default=str), encoding="utf-8"
    )

    print("\n  Predictions:")
    for t in TARGET_COLS:
        if t in sub.columns:
            s = sub[t]
            zeros = (s == 0).sum()
            print(f"    {t:<18}: mean={s.mean():>8.3f}  max={s.max():>8.3f}  zeros={zeros}")

    print("\n✓ Pipeline complete.")


if __name__ == "__main__":
    main()
