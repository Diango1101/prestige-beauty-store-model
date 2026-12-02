"""Prestige Beauty Store Performance Four-Quadrant Mathematical Model.

Evaluates offline prestige beauty counters/boutiques along two orthogonal axes:
  - X-axis (TPI): External Traffic Potential Index (Mall -> Floor -> Passing)
  - Y-axis (OEI): Store Operating Effectiveness Index (AR, CR, ATV, Customer Mix, SAR)

Outputs a three-layer tagging system:
  - Level 1: Core Four-Quadrant Strategic Tag (with EWMA smoothing & hysteresis)
  - Level 2: Funnel Bottleneck & Strength Diagnostic Tags (hourly congestion, mix, ATV, etc.)
  - Level 3: Competitor Benchmark Audit Tag & Period-over-Period Migration Tag
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


REQUIRED_STORE_COLS = [
    "store_id",
    "store_name",
    "period",
    "peer_group",
    "store_age_months",
    "mall_traffic",
    "floor_traffic",
    "passing_traffic",
    "conversion_rate",
    "sales_achievement_rate",
    "atv",
    "new_customers",
    "old_customers",
]

REQUIRED_HOURLY_COLS = ["store_id", "period", "hour", "entry_traffic"]


@dataclass
class ModelConfig:
    """Calibrated parameters for the Prestige Beauty (高端美妆) retail sector."""

    # X-axis prior weights (External Traffic Potential)
    x_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "mall_traffic": 0.20,
            "floor_traffic": 0.30,
            "passing_traffic": 0.50,
        }
    )

    # Y-axis prior weights (Store Operating Effectiveness - Prestige Beauty calibrated)
    y_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "sales_achievement_rate": 0.25,
            "conversion_rate": 0.22,
            "atv": 0.20,
            "customer_mix_health": 0.18,
            "attraction_power": 0.15,
        }
    )

    weight_mode: str = "prior"  # "prior" or "hybrid" (prior + CRITIC objective)
    prior_lambda: float = 0.60  # Weight of business prior in hybrid mode

    # Preprocessing & statistical robustness
    winsor_limits: Tuple[float, float] = (0.02, 0.98)
    min_peer_group_size: int = 5
    min_stores_for_elasticity: int = 20

    # Prestige Beauty customer mix target returning ratio by store maturity (months)
    target_old_ratio_new: float = 0.20  # < 6 months
    target_old_ratio_growing: float = 0.35  # 6 - 12 months
    target_old_ratio_mature: float = 0.48  # >= 12 months
    old_ratio_sigma: float = 0.18

    # Quadrant scoring & anti-jitter smoothing
    score_logistic_k: float = 0.65  # Smooth 0-100 mapping (~15 pts/sigma near center, preserves tail order)
    ewma_alpha: float = 0.60
    hysteresis_margin: float = 3.0  # +/- points around 50 split line
    neutral_radius: float = 5.0  # distance from (50, 50) for balanced nuance
    star_sar_gate: float = 0.90  # minimum SAR for pure Q1 Star Store

    # Diagnostic thresholds
    z_weak_threshold: float = -0.67
    z_strong_threshold: float = 0.67
    comp_delta_threshold: float = 0.10
    comp_audit_divergence: float = 0.35

    def __post_init__(self) -> None:
        if self.weight_mode not in {"prior", "hybrid"}:
            raise ValueError("weight_mode must be 'prior' or 'hybrid'.")

        for name, value in (("prior_lambda", self.prior_lambda), ("ewma_alpha", self.ewma_alpha)):
            if (
                not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{name} must be a finite number in [0, 1].")


@dataclass
class ModelOutput:
    """Structured return bundle of the four-quadrant model."""

    results: pd.DataFrame
    weights_summary: pd.DataFrame
    audit_log: pd.DataFrame


def validate_inputs(store_df: pd.DataFrame, hourly_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Single boundary validation for raw store-period and hourly entry tables."""
    missing_store = [c for c in REQUIRED_STORE_COLS if c not in store_df.columns]
    if missing_store:
        raise ValueError(f"Missing required columns in store_period_metrics: {missing_store}")

    missing_hourly = [c for c in REQUIRED_HOURLY_COLS if c not in hourly_df.columns]
    if missing_hourly:
        raise ValueError(f"Missing required columns in hourly_entry_traffic: {missing_hourly}")
    if store_df.empty:
        raise ValueError("store_period_metrics must contain at least one row.")

    s_df = store_df.copy()
    h_df = hourly_df.copy()

    for col in ["store_id", "store_name", "period", "peer_group"]:
        values = s_df[col].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"Column '{col}' cannot contain blank values.")
        s_df[col] = values.astype(str)

    if not s_df["period"].str.fullmatch(r"(?!0000)\d{4}-(0[1-9]|1[0-2])").all():
        raise ValueError("Column 'period' must use a valid YYYY-MM month, such as '2026-11'.")

    if s_df.duplicated(subset=["store_id", "period"]).any():
        dups = s_df[s_df.duplicated(subset=["store_id", "period"], keep=False)][["store_id", "period"]]
        raise ValueError(f"Duplicate (store_id, period) rows found:\n{dups.head(5)}")

    positive_cols = ["mall_traffic", "floor_traffic", "passing_traffic", "atv"]
    for col in positive_cols:
        s_df[col] = pd.to_numeric(s_df[col], errors="raise")
        if not np.isfinite(s_df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Column '{col}' must contain finite numeric values.")
        if (s_df[col] <= 0).any():
            raise ValueError(f"Column '{col}' must be strictly positive.")

    non_neg_cols = ["store_age_months", "conversion_rate", "sales_achievement_rate", "new_customers", "old_customers"]
    for col in non_neg_cols:
        s_df[col] = pd.to_numeric(s_df[col], errors="raise")
        if not np.isfinite(s_df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Column '{col}' must contain finite numeric values.")
        if (s_df[col] < 0).any():
            raise ValueError(f"Column '{col}' cannot contain negative values.")

    if (s_df["conversion_rate"] > 1.0).any():
        raise ValueError("Column 'conversion_rate' must be within [0, 1] (e.g., 0.18 for 18%).")

    for opt_col in ["actual_sales", "competitor_sales"]:
        if opt_col in s_df.columns:
            raw_values = s_df[opt_col]
            blank_values = raw_values.isna() | raw_values.astype("string").str.strip().eq("").fillna(False)
            numeric_values = pd.to_numeric(raw_values.mask(blank_values), errors="raise")
            present_values = numeric_values[~blank_values]
            if not np.isfinite(present_values.to_numpy(dtype=float)).all():
                raise ValueError(f"Column '{opt_col}' must contain finite numeric values or be blank.")
            if (present_values < 0).any():
                raise ValueError(f"Column '{opt_col}' cannot contain negative values.")
            s_df[opt_col] = numeric_values
        else:
            s_df[opt_col] = np.nan

    for col in ["store_id", "period"]:
        values = h_df[col].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"Hourly column '{col}' cannot contain blank values.")
        h_df[col] = values.astype(str)
    if not h_df["period"].str.fullmatch(r"(?!0000)\d{4}-(0[1-9]|1[0-2])").all():
        raise ValueError("Hourly column 'period' must use a valid YYYY-MM month, such as '2026-11'.")

    hour_values = pd.to_numeric(h_df["hour"], errors="raise")
    if not np.isfinite(hour_values.to_numpy(dtype=float)).all() or not hour_values.eq(np.floor(hour_values)).all():
        raise ValueError("Column 'hour' must contain finite integer clock hours in [0, 23].")
    if ((hour_values < 0) | (hour_values > 23)).any():
        raise ValueError("Column 'hour' must contain finite integer clock hours in [0, 23].")
    h_df["hour"] = hour_values.astype(int)
    h_df["entry_traffic"] = pd.to_numeric(h_df["entry_traffic"], errors="raise")
    if not np.isfinite(h_df["entry_traffic"].to_numpy(dtype=float)).all():
        raise ValueError("Column 'entry_traffic' must contain finite numeric values.")
    if (h_df["entry_traffic"] < 0).any():
        raise ValueError("Column 'entry_traffic' in hourly table cannot be negative.")

    # Aggregate in case raw data is at daily x hourly grain
    h_df = h_df.groupby(["store_id", "period", "hour"], as_index=False)["entry_traffic"].sum()

    store_keys = set(zip(s_df["store_id"], s_df["period"]))
    hourly_keys = set(zip(h_df["store_id"], h_df["period"]))
    missing_keys = store_keys - hourly_keys
    if missing_keys:
        sample = sorted(missing_keys)[:5]
        raise ValueError(f"Missing hourly_entry_traffic records for (store_id, period): {sample}")
    orphan_keys = hourly_keys - store_keys
    if orphan_keys:
        sample = sorted(orphan_keys)[:5]
        raise ValueError(f"Orphan hourly_entry_traffic keys without store_period_metrics rows: {sample}")

    return s_df, h_df


def _winsorize(series: pd.Series, limits: Tuple[float, float]) -> pd.Series:
    if len(series) < 10:
        return series.astype(float)
    lo, hi = series.quantile([limits[0], limits[1]])
    return series.clip(lower=lo, upper=hi).astype(float)


def robust_zscore(series: pd.Series, limits: Tuple[float, float] = (0.02, 0.98)) -> pd.Series:
    """Winsorized Median/MAD robust standardization with IQR/STD fallback."""
    w = _winsorize(series.astype(float), limits)
    med = float(w.median())
    mad = float((w - med).abs().median())
    scale = 1.4826 * mad
    if scale < 1e-9:
        iqr = float(w.quantile(0.75) - w.quantile(0.25))
        scale = iqr / 1.349 if iqr > 1e-9 else float(w.std(ddof=0))
    if scale < 1e-9:
        return pd.Series(0.0, index=series.index)
    return (w - med) / scale


def compute_critic_weights(z_df: pd.DataFrame) -> Dict[str, float]:
    """CRITIC weights from contrast intensity and signed Pearson correlation conflict."""
    cols = list(z_df.columns)
    if len(z_df) < 10:
        return {c: 1.0 / len(cols) for c in cols}

    clipped = z_df.clip(-3.0, 3.0)
    span = (clipped.max() - clipped.min()).replace(0.0, 1.0)
    norm = (clipped - clipped.min()) / span

    stds = norm.std(ddof=0).to_numpy()
    corr = norm.corr().fillna(0.0).to_numpy()
    conflict = np.sum(1.0 - corr, axis=1)
    info = stds * conflict

    total = float(info.sum())
    if total <= 1e-9:
        return {c: 1.0 / len(cols) for c in cols}
    return {c: float(v / total) for c, v in zip(cols, info)}


def clean_and_aggregate_hourly(
    store_df: pd.DataFrame, hourly_df: pd.DataFrame
) -> Tuple[pd.DataFrame, List[dict]]:
    """Clean hourly sensor dropouts/glitches against peer hourly curve and extract shape metrics."""
    merged = hourly_df.merge(store_df[["store_id", "period", "peer_group"]], on=["store_id", "period"], how="inner")

    totals = merged.groupby(["store_id", "period"])["entry_traffic"].transform("sum")
    merged["raw_share"] = np.where(totals > 0, merged["entry_traffic"] / totals, 0.0)

    # Peer median hourly curve serves as normal intraday benchmark
    peer_curve = (
        merged.groupby(["period", "peer_group", "hour"])["raw_share"]
        .median()
        .rename("peer_hour_share")
        .reset_index()
    )
    merged = merged.merge(peer_curve, on=["period", "peer_group", "hour"], how="left")

    # Anomaly detection:
    # 1) Dropout: 0 count during an active hour where peer median share >= 3%
    # 2) Glitch spike: single hour > 40% of full day AND > 4x peer median share
    is_dropout = (merged["entry_traffic"] == 0) & (merged["peer_hour_share"] >= 0.03)
    is_spike = (merged["raw_share"] > 0.40) & (merged["raw_share"] > 4.0 * merged["peer_hour_share"].clip(lower=0.02))
    merged["is_anomaly"] = is_dropout | is_spike
    merged["anomaly_type"] = np.where(is_dropout, "小时掉线(0值)", np.where(is_spike, "小时尖峰故障", ""))

    audit_rows: List[dict] = []
    agg_records: List[dict] = []

    for (store_id, period), grp in merged.groupby(["store_id", "period"], sort=False):
        g = grp.sort_values("hour").copy()
        cleaned = g["entry_traffic"].to_numpy(dtype=float, copy=True)
        anomalies = g["is_anomaly"].to_numpy(dtype=bool)
        peer_shares = g["peer_hour_share"].to_numpy(dtype=float)

        if anomalies.any() and (~anomalies).any():
            valid_sum = float(cleaned[~anomalies].sum())
            valid_peer_share = float(peer_shares[~anomalies].sum())
            if valid_sum > 0 and valid_peer_share > 0.20:
                est_total = valid_sum / valid_peer_share
                cleaned[anomalies] = np.round(est_total * peer_shares[anomalies], 1)

            bad_hours = g.loc[anomalies, ["hour", "entry_traffic", "anomaly_type"]]
            detail = ", ".join(
                f"{int(r.hour)}点({r.anomaly_type}:{r.entry_traffic:.0f})" for r in bad_hours.itertuples()
            )
            audit_rows.append(
                {
                    "store_id": store_id,
                    "period": period,
                    "audit_category": "小时客流设备清洗",
                    "detail": f"已按同组时段曲线插补 {int(anomalies.sum())} 个异常小时: {detail}",
                }
            )

        total_entry = float(cleaned.sum())
        n_hours = len(cleaned)
        mean_h = total_entry / n_hours if n_hours > 0 else 0.0
        std_h = float(np.std(cleaned, ddof=0)) if n_hours > 0 else 0.0
        hourly_cv = std_h / mean_h if mean_h > 1e-9 else 0.0

        top_k = min(3, n_hours)
        peak3_share = float(np.sort(cleaned)[-top_k:].sum() / total_entry) if total_entry > 0 else 0.0

        probs = cleaned / total_entry if total_entry > 0 else np.zeros_like(cleaned)
        pos_probs = probs[probs > 0]
        if len(pos_probs) > 1 and n_hours > 1:
            hourly_entropy = float(-np.sum(pos_probs * np.log(pos_probs)) / np.log(n_hours))
        else:
            hourly_entropy = 0.0

        peak_hour = int(g["hour"].iloc[int(np.argmax(cleaned))]) if n_hours > 0 else -1

        agg_records.append(
            {
                "store_id": store_id,
                "period": period,
                "entry_traffic": total_entry,
                "peak3_share": peak3_share,
                "hourly_cv": hourly_cv,
                "hourly_entropy": hourly_entropy,
                "peak_hour": peak_hour,
                "hourly_anomaly_count": int(anomalies.sum()),
            }
        )

    return pd.DataFrame(agg_records), audit_rows


def _target_old_ratio(age_months: float, cfg: ModelConfig) -> float:
    if age_months < 6:
        return cfg.target_old_ratio_new
    if age_months < 12:
        return cfg.target_old_ratio_growing
    return cfg.target_old_ratio_mature


def _score_single_period(
    df_p: pd.DataFrame, cfg: ModelConfig
) -> Tuple[pd.DataFrame, List[dict], List[dict]]:
    """Compute TPI, OEI, standardized sub-scores and Layer 2 diagnostic tags for one period."""
    df = df_p.copy()
    audit_rows: List[dict] = []
    weight_rows: List[dict] = []
    period = str(df["period"].iloc[0])

    # 1. Hardware physical check: entry_traffic <= passing_traffic
    hw_fault = df["entry_traffic"] > df["passing_traffic"]
    df["hardware_flag"] = np.where(hw_fault, "硬件客流异常(进店>过店)", "正常")
    for r in df[hw_fault].itertuples():
        audit_rows.append(
            {
                "store_id": r.store_id,
                "period": period,
                "audit_category": "硬件物理一致性异常",
                "detail": f"进店客流({r.entry_traffic:.0f}) > 过店客流({r.passing_traffic:.0f})，已对进店率做0.95截断保护",
            }
        )

    # 2. Derived funnel & customer metrics
    df["floor_capture_rate"] = df["floor_traffic"] / df["mall_traffic"]
    df["storefront_exposure_rate"] = df["passing_traffic"] / df["floor_traffic"]
    df["raw_attraction_rate"] = (df["entry_traffic"] / df["passing_traffic"]).clip(upper=0.95)

    total_buyers = (df["new_customers"] + df["old_customers"]).replace(0.0, np.nan)
    df["old_customer_ratio"] = (df["old_customers"] / total_buyers).fillna(0.0)
    df["new_customer_conv_rate"] = np.where(df["entry_traffic"] > 0, df["new_customers"] / df["entry_traffic"], 0.0)
    df["target_old_ratio"] = df["store_age_months"].apply(lambda a: _target_old_ratio(float(a), cfg))
    df["mix_balance_score"] = np.exp(
        -0.5 * ((df["old_customer_ratio"] - df["target_old_ratio"]) / cfg.old_ratio_sigma) ** 2
    )

    # 3. Attraction power: log-linear elasticity residual when sample >= threshold (avoids big-mall dilution)
    clean_mask = (~hw_fault) & (df["entry_traffic"] > 0)
    if int(clean_mask.sum()) >= cfg.min_stores_for_elasticity:
        log_p = np.log1p(df.loc[clean_mask, "passing_traffic"].to_numpy(dtype=float))
        log_e = np.log1p(df.loc[clean_mask, "entry_traffic"].to_numpy(dtype=float))
        beta, alpha = np.polyfit(log_p, log_e, 1)
        # Keep elasticity within economically sensible range [0.4, 1.1]
        beta = float(np.clip(beta, 0.4, 1.1))
        alpha = float(np.mean(log_e - beta * log_p))
        effective_e = np.minimum(df["entry_traffic"], 0.95 * df["passing_traffic"])
        df["attraction_raw"] = np.log1p(effective_e) - (alpha + beta * np.log1p(df["passing_traffic"]))
        df["attraction_method"] = f"弹性残差(beta={beta:.2f})"
    else:
        df["attraction_raw"] = df["raw_attraction_rate"]
        df["attraction_method"] = "原始进店率"

    # 4. Log transforms for skewed volume/value metrics
    df["log_mall"] = np.log1p(df["mall_traffic"])
    df["log_floor"] = np.log1p(df["floor_traffic"])
    df["log_passing"] = np.log1p(df["passing_traffic"])
    df["log_atv"] = np.log1p(df["atv"])
    df["log_floor_capture"] = np.log(df["floor_capture_rate"].clip(lower=1e-6))
    df["log_storefront_exp"] = np.log(df["storefront_exposure_rate"].clip(lower=1e-6))

    # 5. Peer-group robust standardization (fallback to global if peer group < min_peer_group_size)
    group_counts = df["peer_group"].value_counts()
    effective_group = df["peer_group"].where(
        df["peer_group"].map(group_counts) >= cfg.min_peer_group_size, "__GLOBAL__"
    )
    df["norm_group"] = effective_group

    z_map = {
        "z_mall": "log_mall",
        "z_floor": "log_floor",
        "z_passing": "log_passing",
        "z_floor_capture": "log_floor_capture",
        "z_storefront_exp": "log_storefront_exp",
        "z_attraction": "attraction_raw",
        "z_cr": "conversion_rate",
        "z_atv": "log_atv",
        "z_ncr": "new_customer_conv_rate",
        "z_mix_balance": "mix_balance_score",
        "z_sar": "sales_achievement_rate",
        "z_hourly_cv": "hourly_cv",
        "z_peak3_share": "peak3_share",
    }
    for z_col, src_col in z_map.items():
        df[z_col] = 0.0
        for g_name, idx in df.groupby("norm_group").groups.items():
            # For small fallback group, standardize against the full period pool
            if g_name == "__GLOBAL__" and len(idx) < len(df):
                full_z = robust_zscore(df[src_col], cfg.winsor_limits)
                df.loc[idx, z_col] = full_z.loc[idx]
            else:
                df.loc[idx, z_col] = robust_zscore(df.loc[idx, src_col], cfg.winsor_limits)

    # Composite Customer Mix Health z-score (50% new acquisition efficiency + 50% returning mix health)
    df["z_customer_mix"] = 0.50 * df["z_ncr"] + 0.50 * df["z_mix_balance"]
    df["z_customer_mix"] = robust_zscore(df["z_customer_mix"], cfg.winsor_limits)

    # 6. Resolve X & Y weights (prior vs hybrid prior+CRITIC)
    x_cols = {"mall_traffic": "z_mall", "floor_traffic": "z_floor", "passing_traffic": "z_passing"}
    y_cols = {
        "sales_achievement_rate": "z_sar",
        "conversion_rate": "z_cr",
        "atv": "z_atv",
        "customer_mix_health": "z_customer_mix",
        "attraction_power": "z_attraction",
    }

    if cfg.weight_mode == "hybrid":
        x_obj = compute_critic_weights(df[list(x_cols.values())].rename(columns={v: k for k, v in x_cols.items()}))
        y_obj = compute_critic_weights(df[list(y_cols.values())].rename(columns={v: k for k, v in y_cols.items()}))
        x_w = {k: cfg.prior_lambda * cfg.x_weights[k] + (1.0 - cfg.prior_lambda) * x_obj[k] for k in x_cols}
        y_w = {k: cfg.prior_lambda * cfg.y_weights[k] + (1.0 - cfg.prior_lambda) * y_obj[k] for k in y_cols}
    else:
        x_obj = {k: np.nan for k in x_cols}
        y_obj = {k: np.nan for k in y_cols}
        x_w = dict(cfg.x_weights)
        y_w = dict(cfg.y_weights)

    for axis, w_prior, w_obj_map, w_final in [
        ("X_外部场域势能(TPI)", cfg.x_weights, x_obj, x_w),
        ("Y_门店经营效能(OEI)", cfg.y_weights, y_obj, y_w),
    ]:
        for metric_key in w_final:
            weight_rows.append(
                {
                    "period": period,
                    "axis": axis,
                    "metric": metric_key,
                    "prior_weight": round(w_prior[metric_key], 4),
                    "critic_weight": round(w_obj_map[metric_key], 4) if not np.isnan(w_obj_map[metric_key]) else np.nan,
                    "final_weight": round(w_final[metric_key], 4),
                    "weight_mode": cfg.weight_mode,
                }
            )

    # 7. Raw composite scores -> smooth 0-100 logistic scale (50 = median, ~15 pts/sigma near center, no hard wall clipping)
    df["tpi_raw"] = sum(x_w[k] * df[col] for k, col in x_cols.items())
    df["oei_raw"] = sum(y_w[k] * df[col] for k, col in y_cols.items())

    z_tpi = robust_zscore(df["tpi_raw"], cfg.winsor_limits)
    z_oei = robust_zscore(df["oei_raw"], cfg.winsor_limits)
    df["x_score_raw"] = 100.0 / (1.0 + np.exp(-cfg.score_logistic_k * z_tpi))
    df["y_score_raw"] = 100.0 / (1.0 + np.exp(-cfg.score_logistic_k * z_oei))

    # 8. Level 2 Funnel Diagnostic Tags (Prestige Beauty specific)
    df["process_z"] = (df["z_attraction"] + df["z_cr"] + df["z_atv"] + df["z_customer_mix"]) / 4.0

    bottlenecks_list: List[str] = []
    strengths_list: List[str] = []

    for r in df.itertuples():
        b_tags: List[str] = []
        s_tags: List[str] = []

        # Location / corridor bottleneck
        if r.z_mall > 0.30 and (r.z_floor_capture < cfg.z_weak_threshold or r.z_storefront_exp < cfg.z_weak_threshold):
            b_tags.append("铺位动线死角")

        # Attraction bottleneck
        if r.z_passing > 0.0 and r.z_attraction < cfg.z_weak_threshold:
            b_tags.append("过门不入(门头吸客弱)")
        elif r.z_attraction > cfg.z_strong_threshold:
            s_tags.append("强吸客门头")

        # Conversion & Hourly Congestion diagnosis (BA High-Touch bottleneck)
        is_congested = (r.z_hourly_cv > cfg.z_strong_threshold) or (r.z_peak3_share > cfg.z_strong_threshold)
        if r.z_cr < cfg.z_weak_threshold:
            if is_congested:
                b_tags.append("BA排班错配/高峰拥堵漏单")
            else:
                b_tags.append("常规转化薄弱(试妆/货盘待查)")
        elif r.z_cr > cfg.z_strong_threshold:
            s_tags.append("高转化标杆")

        # ATV diagnosis (Prestige Beauty upselling / set building)
        if r.z_atv < cfg.z_weak_threshold:
            if r.z_cr >= 0.0:
                b_tags.append("低客单稀释(引流品/单品依赖)")
            else:
                b_tags.append("客单偏低(连带/套组不足)")
        elif r.z_atv > cfg.z_strong_threshold:
            s_tags.append("高客单套组专家")

        # Customer mix diagnosis (VIP retention vs new customer acquisition)
        if r.old_customer_ratio > r.target_old_ratio + 0.12 and r.z_ncr < -0.50:
            b_tags.append("吃老本/自然拉新枯竭")
        elif r.store_age_months >= 12 and r.old_customer_ratio < r.target_old_ratio - 0.12:
            b_tags.append("VIP留存流失预警")
        elif r.z_ncr > 0.50 and r.mix_balance_score >= 0.85:
            s_tags.append("新老双驱动标杆")

        # Target calibration check
        if r.process_z > 0.50 and r.sales_achievement_rate < 0.90:
            b_tags.append("目标疑似偏高/外部失速")
        elif r.process_z < -0.50 and r.sales_achievement_rate >= 1.00:
            b_tags.append("目标偏松/流量红利掩盖短板")

        bottlenecks_list.append(" | ".join(b_tags) if b_tags else "无显著漏斗断层")
        strengths_list.append(" | ".join(s_tags) if s_tags else "-")

    df["level2_bottleneck_tags"] = bottlenecks_list
    df["level2_strength_tags"] = strengths_list

    return df, audit_rows, weight_rows


def _quadrant_from_xy(x: float, y: float) -> str:
    if x >= 50.0 and y >= 50.0:
        return "Q1_明星标杆店"
    if x >= 50.0 and y < 50.0:
        return "Q4_流量漏斗店"
    if x < 50.0 and y >= 50.0:
        return "Q2_逆势精耕店"
    return "Q3_双弱预警店"


def _apply_smoothing_quadrant_and_layer3(
    df_all: pd.DataFrame, cfg: ModelConfig
) -> Tuple[pd.DataFrame, List[dict]]:
    """Apply EWMA smoothing, hysteresis quadrant assignment, migration tags, and competitor audit."""
    df = df_all.sort_values(["store_id", "period"]).copy()
    audit_rows: List[dict] = []

    # Approximate sales proxy when actual_sales is missing: E * CR * ATV
    df["sales_proxy"] = np.where(
        df["actual_sales"].notna(),
        df["actual_sales"],
        df["entry_traffic"] * df["conversion_rate"] * df["atv"],
    )

    x_smooth_col: List[float] = []
    y_smooth_col: List[float] = []
    q_code_col: List[str] = []
    q_label_col: List[str] = []
    q_star_col: List[bool] = []
    q_dist_col: List[float] = []
    q_nuance_col: List[str] = []
    migration_col: List[str] = []
    comp_delta_col: List[float] = []
    comp_tag_col: List[str] = []

    for store_id, grp in df.groupby("store_id", sort=False):
        prev_x = np.nan
        prev_y = np.nan
        prev_q = ""
        prev_sales = np.nan
        prev_comp = np.nan
        prev_ext_idx = np.nan

        for r in grp.itertuples():
            # 1. EWMA smoothing
            if np.isnan(prev_x):
                sx = float(r.x_score_raw)
                sy = float(r.y_score_raw)
            else:
                sx = cfg.ewma_alpha * float(r.x_score_raw) + (1.0 - cfg.ewma_alpha) * prev_x
                sy = cfg.ewma_alpha * float(r.y_score_raw) + (1.0 - cfg.ewma_alpha) * prev_y

            # 2. Quadrant assignment with hysteresis anti-jitter band around 50
            raw_q = _quadrant_from_xy(sx, sy)
            in_x_band = abs(sx - 50.0) <= cfg.hysteresis_margin
            in_y_band = abs(sy - 50.0) <= cfg.hysteresis_margin
            if prev_q and raw_q != prev_q and (in_x_band or in_y_band):
                # Keep previous quadrant if cross-axis movement stays inside hysteresis buffer
                crossed_x_only = (raw_q[:2] in ("Q1", "Q2") and prev_q[:2] in ("Q1", "Q2")) or (
                    raw_q[:2] in ("Q3", "Q4") and prev_q[:2] in ("Q3", "Q4")
                )
                crossed_y_only = (raw_q[:2] in ("Q1", "Q4") and prev_q[:2] in ("Q1", "Q4")) or (
                    raw_q[:2] in ("Q2", "Q3") and prev_q[:2] in ("Q2", "Q3")
                )
                if (crossed_x_only and in_x_band) or (crossed_y_only and in_y_band) or (in_x_band and in_y_band):
                    final_q = prev_q
                else:
                    final_q = raw_q
            else:
                final_q = raw_q

            # Keep geometric quadrant assignment separate from the business star qualification gate.
            star_qualified = final_q[:2] == "Q1" and r.sales_achievement_rate >= cfg.star_sar_gate
            if final_q[:2] == "Q1" and not star_qualified:
                display_q = "Q1_相对领先(未达底线)"
            else:
                display_q = final_q

            dist = float(np.hypot(sx - 50.0, sy - 50.0))
            if dist < cfg.neutral_radius:
                nuance = "中位均衡(临界)"
            elif dist >= 20.0:
                nuance = "高度典型"
            else:
                nuance = "特征明确"

            # 3. Period migration tag
            if not prev_q:
                mig = "首期建档"
            elif final_q == prev_q:
                mig = "象限稳定"
            elif prev_q[:2] in ("Q4", "Q3") and final_q[:2] in ("Q1", "Q2"):
                mig = f"内功跃升({prev_q[:2]}->{final_q[:2]})"
            elif prev_q[:2] in ("Q1", "Q2") and final_q[:2] in ("Q4", "Q3"):
                mig = f"效能滑落预警({prev_q[:2]}->{final_q[:2]})"
            elif prev_q[:2] in ("Q1", "Q4") and final_q[:2] in ("Q2", "Q3"):
                mig = f"场域衰退({prev_q[:2]}->{final_q[:2]})"
            else:
                mig = f"场域回暖({prev_q[:2]}->{final_q[:2]})"

            # 4. Competitor Layer 3 audit (strictly excluded from X/Y scoring)
            cur_ext_idx = 0.5 * np.log1p(r.mall_traffic) + 0.5 * np.log1p(r.floor_traffic)
            cur_comp = float(r.competitor_sales) if pd.notna(r.competitor_sales) else np.nan
            cur_sales = float(r.sales_proxy)

            delta_r = np.nan
            zero_sales = (
                cur_sales <= 0
                or (not np.isnan(cur_comp) and cur_comp <= 0)
                or (not np.isnan(prev_sales) and prev_sales <= 0)
                or (not np.isnan(prev_comp) and prev_comp <= 0)
            )
            if zero_sales:
                c_tag = "\u9500\u552e\u989d\u4e3a\u96f6(\u589e\u901f\u4e0d\u53ef\u6bd4)"
            elif np.isnan(cur_comp):
                c_tag = "缺竞品参考"
            elif np.isnan(prev_comp) or np.isnan(prev_sales):
                c_tag = "竞品基期建档中"
            else:
                g_self = float(np.log(cur_sales / prev_sales))
                g_comp = float(np.log(cur_comp / prev_comp))
                g_ext = float(cur_ext_idx - prev_ext_idx)
                delta_r = g_self - g_comp

                # Anti-manipulation sanity check against objective mall/floor traffic trend
                suspicious_underreport = (g_ext - g_comp > cfg.comp_audit_divergence) and (delta_r > 0.25)
                extreme_divergence = abs(g_comp - g_ext) > 0.55
                if suspicious_underreport or extreme_divergence:
                    c_tag = "竞品数据存疑(不采信)"
                    audit_rows.append(
                        {
                            "store_id": store_id,
                            "period": r.period,
                            "audit_category": "竞品上报异常审计",
                            "detail": (
                                f"竞品填报对数增速({g_comp:+.1%})与商场/楼层客观客流增速({g_ext:+.1%})严重背离，"
                                f"本店增速({g_self:+.1%})，已自动屏蔽该条竞品结论"
                            ),
                        }
                    )
                elif g_self < -0.08 and g_comp < -0.08 and g_ext < -0.08 and abs(delta_r) <= cfg.comp_delta_threshold:
                    c_tag = "商圈共寒(同跌校准)"
                elif delta_r > cfg.comp_delta_threshold:
                    c_tag = "跑赢竞品(份额扩张)"
                elif delta_r < -cfg.comp_delta_threshold:
                    c_tag = "跑输竞品(份额流失预警)"
                else:
                    c_tag = "与竞品趋势持平"

            x_smooth_col.append(round(sx, 2))
            y_smooth_col.append(round(sy, 2))
            q_code_col.append(final_q[:2])
            q_label_col.append(display_q)
            q_star_col.append(bool(star_qualified))
            q_dist_col.append(round(dist, 2))
            q_nuance_col.append(nuance)
            migration_col.append(mig)
            comp_delta_col.append(round(delta_r, 4) if not np.isnan(delta_r) else np.nan)
            comp_tag_col.append(c_tag)

            prev_x, prev_y, prev_q = sx, sy, final_q
            prev_sales, prev_comp, prev_ext_idx = cur_sales, cur_comp, cur_ext_idx

    df["x_score"] = x_smooth_col
    df["y_score"] = y_smooth_col
    df["quadrant_code"] = q_code_col
    df["level1_quadrant_tag"] = q_label_col
    df["star_qualified"] = q_star_col
    df["quadrant_intensity"] = q_dist_col
    df["quadrant_intensity_band"] = q_nuance_col
    df["level3_migration_tag"] = migration_col
    df["competitor_growth_delta"] = comp_delta_col
    df["level3_competitor_tag"] = comp_tag_col

    return df, audit_rows


def evaluate_stores(
    store_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    config: ModelConfig | None = None,
) -> ModelOutput:
    """Run the full end-to-end Prestige Beauty four-quadrant evaluation pipeline."""
    cfg = config or ModelConfig()
    s_df, h_df = validate_inputs(store_df, hourly_df)

    hourly_agg, hourly_audits = clean_and_aggregate_hourly(s_df, h_df)
    merged = s_df.merge(hourly_agg, on=["store_id", "period"], how="inner")

    period_frames: List[pd.DataFrame] = []
    all_audits: List[dict] = list(hourly_audits)
    all_weights: List[dict] = []

    for period in sorted(merged["period"].unique()):
        scored, p_audits, p_weights = _score_single_period(merged[merged["period"] == period], cfg)
        period_frames.append(scored)
        all_audits.extend(p_audits)
        all_weights.extend(p_weights)

    combined = pd.concat(period_frames, ignore_index=True)
    final_df, l3_audits = _apply_smoothing_quadrant_and_layer3(combined, cfg)
    all_audits.extend(l3_audits)

    # Order columns cleanly for business & analytics readability
    ordered_cols = [
        "period",
        "store_id",
        "store_name",
        "peer_group",
        "store_age_months",
        "x_score",
        "y_score",
        "quadrant_code",
        "level1_quadrant_tag",
        "star_qualified",
        "quadrant_intensity",
        "quadrant_intensity_band",
        "level2_bottleneck_tags",
        "level2_strength_tags",
        "level3_competitor_tag",
        "level3_migration_tag",
        "hardware_flag",
        # Key raw & derived operational metrics
        "mall_traffic",
        "floor_traffic",
        "passing_traffic",
        "entry_traffic",
        "raw_attraction_rate",
        "attraction_method",
        "conversion_rate",
        "sales_achievement_rate",
        "atv",
        "new_customers",
        "old_customers",
        "old_customer_ratio",
        "target_old_ratio",
        "new_customer_conv_rate",
        "mix_balance_score",
        "peak3_share",
        "hourly_cv",
        "hourly_entropy",
        "peak_hour",
        "hourly_anomaly_count",
        "actual_sales",
        "competitor_sales",
        "competitor_growth_delta",
        # Underlying scores for deep-dive traceability
        "x_score_raw",
        "y_score_raw",
        "z_mall",
        "z_floor",
        "z_passing",
        "z_attraction",
        "z_cr",
        "z_atv",
        "z_customer_mix",
        "z_sar",
    ]
    final_df = final_df[ordered_cols].sort_values(["period", "quadrant_code", "quadrant_intensity"], ascending=[True, True, False])

    weights_df = pd.DataFrame(all_weights)
    audit_df = (
        pd.DataFrame(all_audits)
        if all_audits
        else pd.DataFrame(columns=["store_id", "period", "audit_category", "detail"])
    )

    return ModelOutput(results=final_df.reset_index(drop=True), weights_summary=weights_df, audit_log=audit_df)
