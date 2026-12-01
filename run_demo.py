"""CLI runner & Prestige Beauty 40-store x 2-period simulation + verification suite."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from report_exporter import export_excel_report, export_html_dashboard
from store_quadrant_model import ModelConfig, evaluate_stores


BASE_HOURS = list(range(10, 22))  # 10:00 - 21:00 (12 operating hours)
NORMAL_HOUR_WEIGHTS = np.array([0.04, 0.06, 0.08, 0.09, 0.11, 0.12, 0.11, 0.09, 0.10, 0.09, 0.07, 0.04])
CONGESTED_HOUR_WEIGHTS = np.array([0.02, 0.03, 0.04, 0.05, 0.18, 0.22, 0.19, 0.08, 0.08, 0.05, 0.04, 0.02])


def generate_prestige_beauty_demo_data(seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic 40-store x 2-period Prestige Beauty dataset including edge cases."""
    rng = np.random.default_rng(seed)
    periods = ["2026-10", "2026-11"]

    # Named benchmark/diagnostic archetype stores for automated verification
    archetypes = {
        "S001": ("上海恒隆旗舰店", "T1_高奢旗舰", 48, "star"),
        "S002": ("北京SKP一楼专柜", "T1_高奢旗舰", 60, "leaky_congested"),
        "S003": ("南京德基美妆精品店", "T1_高奢旗舰", 36, "hidden_gem"),
        "S004": ("深圳万象城老客专柜", "T1_高奢旗舰", 54, "eat_old_vip"),
        "S005": ("成都太古里流量店", "T1_高奢旗舰", 24, "low_atv_dilution"),
        "S006": ("杭州武林银泰店", "T1_高奢旗舰", 40, "suspicious_comp"),
        "S007": ("广州天环异常设备店", "T1_高奢旗舰", 30, "hw_fault"),
        "S008": ("重庆时代广场店", "T1_高奢旗舰", 42, "distress"),
    }

    store_specs = []
    for i in range(1, 41):
        sid = f"S{i:03d}"
        if sid in archetypes:
            name, group, age, mode = archetypes[sid]
        else:
            group = "T1_高奢旗舰" if i <= 20 else "T2_核心百货"
            city_pool = ["上海", "北京", "广州", "深圳", "杭州", "成都", "南京", "武汉", "西安", "苏州"]
            mall_pool = ["万象城", "国金中心", "恒隆", "银泰", "大悦城", "来福士", "凯德", "久光"]
            name = f"{city_pool[i % len(city_pool)]}{mall_pool[(i * 3) % len(mall_pool)]}{i:02d}号柜"
            age = int(rng.choice([4, 9, 18, 30, 48, 60]))
            mode = "normal"
        store_specs.append((sid, name, group, age, mode))

    store_rows = []
    hourly_rows = []

    for sid, name, group, age, mode in store_specs:
        is_t1 = group == "T1_高奢旗舰"
        base_mall = rng.uniform(750, 1200) if is_t1 else rng.uniform(420, 720)
        base_floor = base_mall * rng.uniform(22, 34)
        base_pass = base_floor * rng.uniform(0.14, 0.24)
        base_ar = rng.uniform(0.10, 0.17)
        base_cr = rng.uniform(0.14, 0.22)
        base_atv = rng.uniform(1650, 2600) if is_t1 else rng.uniform(1150, 1850)
        base_sar = rng.uniform(0.86, 1.12)
        base_old_share = (0.20 if age < 6 else 0.35 if age < 12 else 0.48) + rng.normal(0, 0.05)
        hour_profile = NORMAL_HOUR_WEIGHTS.copy()

        # Shape archetype profiles
        if mode == "star":
            base_mall, base_floor, base_pass = 1280, 42000, 10500
            base_ar, base_cr, base_atv, base_sar, base_old_share = 0.21, 0.27, 2950, 1.18, 0.47
        elif mode == "leaky_congested":
            base_mall, base_floor, base_pass = 1320, 44000, 11200
            base_ar, base_cr, base_atv, base_sar, base_old_share = 0.16, 0.085, 1900, 0.78, 0.44
            hour_profile = CONGESTED_HOUR_WEIGHTS.copy()
        elif mode == "hidden_gem":
            base_mall, base_floor, base_pass = 520, 13000, 2600
            base_ar, base_cr, base_atv, base_sar, base_old_share = 0.24, 0.29, 3100, 1.16, 0.49
        elif mode == "eat_old_vip":
            base_mall, base_floor, base_pass = 980, 30000, 6800
            base_ar, base_cr, base_atv, base_sar, base_old_share = 0.11, 0.15, 2500, 0.94, 0.78
        elif mode == "low_atv_dilution":
            base_mall, base_floor, base_pass = 1150, 36000, 8800
            base_ar, base_cr, base_atv, base_sar, base_old_share = 0.17, 0.23, 820, 0.84, 0.40
        elif mode == "suspicious_comp":
            base_mall, base_floor, base_pass = 950, 29000, 6200
            base_ar, base_cr, base_atv, base_sar, base_old_share = 0.14, 0.17, 2100, 0.98, 0.46
        elif mode == "hw_fault":
            base_mall, base_floor, base_pass = 900, 26000, 4500
            base_ar, base_cr, base_atv, base_sar, base_old_share = 1.15, 0.16, 2000, 0.95, 0.45
        elif mode == "distress":
            base_mall, base_floor, base_pass = 460, 11000, 2100
            base_ar, base_cr, base_atv, base_sar, base_old_share = 0.075, 0.09, 1280, 0.68, 0.25

        comp_ratio = rng.uniform(0.85, 1.25)

        for p_idx, period in enumerate(periods):
            mom = 1.0 if p_idx == 0 else rng.uniform(0.95, 1.08)
            mall = round(base_mall * mom * rng.uniform(0.97, 1.03), 1)
            floor = round(base_floor * mom * rng.uniform(0.96, 1.04), 0)
            passing = round(base_pass * mom * rng.uniform(0.96, 1.04), 0)
            entry_total = max(50.0, round(passing * base_ar * rng.uniform(0.95, 1.05), 0))

            cr = float(np.clip(base_cr * rng.uniform(0.95, 1.05), 0.04, 0.45))
            atv = round(base_atv * rng.uniform(0.96, 1.04), 1)
            sar = round(base_sar * rng.uniform(0.96, 1.04), 4)
            orders = max(5, int(round(entry_total * cr)))
            old_ratio = float(np.clip(base_old_share + rng.normal(0, 0.015), 0.08, 0.88))
            old_cust = int(round(orders * old_ratio))
            new_cust = max(1, orders - old_cust)
            actual_sales = round(orders * atv, 2)

            # Competitor sales with intentional anomaly on S006 in period 2
            if mode == "suspicious_comp" and p_idx == 1:
                # Mall/floor flat or up, yet manager claims competitor collapsed -55%
                comp_sales = round(actual_sales * comp_ratio * 0.42, 2)
            else:
                comp_sales = round(actual_sales * comp_ratio * rng.uniform(0.92, 1.09), 2)

            store_rows.append(
                {
                    "store_id": sid,
                    "store_name": name,
                    "period": period,
                    "peer_group": group,
                    "store_age_months": age + p_idx,
                    "mall_traffic": mall,
                    "floor_traffic": floor,
                    "passing_traffic": passing,
                    "conversion_rate": round(cr, 4),
                    "sales_achievement_rate": sar,
                    "atv": atv,
                    "new_customers": new_cust,
                    "old_customers": old_cust,
                    "actual_sales": actual_sales,
                    "competitor_sales": comp_sales,
                }
            )

            # Distribute hourly entry traffic + inject sensor dropout on S007 in period 2
            w = hour_profile * rng.uniform(0.92, 1.08, size=len(BASE_HOURS))
            w = w / w.sum()
            h_counts = np.round(entry_total * w)
            if mode == "hw_fault" and p_idx == 1:
                h_counts[4] = 0  # Simulated sensor offline hour at 14:00
            for hr, cnt in zip(BASE_HOURS, h_counts):
                hourly_rows.append(
                    {
                        "store_id": sid,
                        "period": period,
                        "hour": hr,
                        "entry_traffic": float(cnt),
                    }
                )

    return pd.DataFrame(store_rows), pd.DataFrame(hourly_rows)


def export_input_template(template_path: Path, store_df: pd.DataFrame, hourly_df: pd.DataFrame) -> None:
    """Create a clean 3-store sample Excel template users can overwrite with real data."""
    template_path.parent.mkdir(parents=True, exist_ok=True)
    sample_ids = store_df["store_id"].unique()[:3]
    s_tpl = store_df[store_df["store_id"].isin(sample_ids)].copy()
    h_tpl = hourly_df[hourly_df["store_id"].isin(sample_ids)].copy()
    with pd.ExcelWriter(template_path, engine="openpyxl") as writer:
        s_tpl.to_excel(writer, sheet_name="store_period_metrics", index=False)
        h_tpl.to_excel(writer, sheet_name="hourly_entry_traffic", index=False)


def verify_demo_archetypes(results: pd.DataFrame) -> None:
    """Run targeted business-logic assertions against known Prestige Beauty archetypes."""
    latest = results[results["period"] == results["period"].max()].set_index("store_id")

    checks = [
        ("S001 明星标杆店", latest.loc["S001", "quadrant_code"] == "Q1"),
        (
            "S002 流量漏斗 + 高峰拥堵漏单",
            latest.loc["S002", "quadrant_code"] == "Q4"
            and "高峰拥堵漏单" in latest.loc["S002", "level2_bottleneck_tags"],
        ),
        ("S003 逆势精耕店", latest.loc["S003", "quadrant_code"] == "Q2"),
        ("S004 吃老本/自然拉新枯竭", "吃老本" in latest.loc["S004", "level2_bottleneck_tags"]),
        ("S005 低客单稀释预警", "低客单稀释" in latest.loc["S005", "level2_bottleneck_tags"]),
        ("S006 竞品虚报拦截", "存疑" in latest.loc["S006", "level3_competitor_tag"]),
        (
            "S007 硬件异常拦截 + 小时掉线插补",
            latest.loc["S007", "hardware_flag"] != "正常" and latest.loc["S007", "hourly_anomaly_count"] >= 1,
        ),
        ("S008 双弱预警店", latest.loc["S008", "quadrant_code"] == "Q3"),
    ]

    print("\n=== 高端美妆典型场景验收测试 ===")
    failed = []
    for name, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
        if not passed:
            failed.append(name)
    if failed:
        raise AssertionError(f"Archetype verification failed: {failed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prestige Beauty Store Four-Quadrant Evaluation Model")
    parser.add_argument("--input", type=Path, default=None, help="Path to input Excel file with two required sheets.")
    parser.add_argument("--weight-mode", choices=["prior", "hybrid"], default="prior", help="Weighting strategy.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for output reports.")
    args = parser.parse_args()

    is_demo = args.input is None
    if is_demo:
        store_df, hourly_df = generate_prestige_beauty_demo_data()
        export_input_template(Path("templates/input_template.xlsx"), store_df, hourly_df)
    else:
        store_df = pd.read_excel(args.input, sheet_name="store_period_metrics")
        hourly_df = pd.read_excel(args.input, sheet_name="hourly_entry_traffic")

    cfg = ModelConfig(weight_mode=args.weight_mode)
    output = evaluate_stores(store_df, hourly_df, config=cfg)

    excel_out = args.output_dir / "store_quadrant_results.xlsx"
    html_out = args.output_dir / "store_quadrant_report.html"
    export_excel_report(output, excel_out)
    export_html_dashboard(output, html_out)

    latest_period = str(output.results["period"].max())
    latest = output.results[output.results["period"] == latest_period]

    print(f"=== 评估完成 (最新周期: {latest_period} | 门店数: {len(latest)} | 权重模式: {args.weight_mode}) ===")
    print("\n四象限分布:")
    print(latest["level1_quadrant_tag"].value_counts().to_string())

    print("\n典型样板门店打标结果 (前8家):")
    preview_cols = [
        "store_id",
        "store_name",
        "x_score",
        "y_score",
        "level1_quadrant_tag",
        "level2_bottleneck_tags",
        "level3_competitor_tag",
    ]
    print(latest.sort_values("store_id").head(8)[preview_cols].to_string(index=False))

    if is_demo:
        verify_demo_archetypes(output.results)

    print(f"\nExcel 报告已生成: {excel_out.resolve()}")
    print(f"HTML 看板已生成:  {html_out.resolve()}")


if __name__ == "__main__":
    main()
