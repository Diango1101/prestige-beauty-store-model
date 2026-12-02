import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from report_exporter import export_excel_report, export_html_dashboard
from run_demo import generate_prestige_beauty_demo_data
from store_quadrant_model import (
    ModelConfig,
    ModelOutput,
    _apply_smoothing_quadrant_and_layer3,
    compute_critic_weights,
    evaluate_stores,
    validate_inputs,
)


def sample_tables():
    stores = pd.DataFrame(
        [
            {
                "store_id": "S001",
                "store_name": "Sample Store",
                "period": "2026-02",
                "peer_group": "T1",
                "store_age_months": 18,
                "mall_traffic": 10000,
                "floor_traffic": 5000,
                "passing_traffic": 1000,
                "conversion_rate": 0.2,
                "sales_achievement_rate": 1.0,
                "atv": 1000,
                "new_customers": 20,
                "old_customers": 30,
                "actual_sales": 100000,
                "competitor_sales": 90000,
            }
        ]
    )
    hourly = pd.DataFrame(
        [
            {"store_id": "S001", "period": "2026-02", "hour": 10, "entry_traffic": 40},
            {"store_id": "S001", "period": "2026-02", "hour": 11, "entry_traffic": 60},
        ]
    )
    return stores, hourly


class InputContractTests(unittest.TestCase):
    def setUp(self):
        self.stores, self.hourly = sample_tables()

    def test_required_numeric_fields_reject_nan_and_infinity(self):
        for column in (
            "store_age_months",
            "mall_traffic",
            "floor_traffic",
            "passing_traffic",
            "conversion_rate",
            "sales_achievement_rate",
            "atv",
            "new_customers",
            "old_customers",
        ):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(column=column, value=value):
                    stores = self.stores.copy()
                    stores[column] = stores[column].astype(float)
                    stores.loc[0, column] = value
                    with self.assertRaises(ValueError):
                        validate_inputs(stores, self.hourly)

    def test_keys_and_month_period_are_validated(self):
        for column, value in (("store_id", " "), ("store_name", None), ("peer_group", ""), ("period", "2026-2")):
            with self.subTest(column=column, value=value):
                stores = self.stores.copy()
                stores.loc[0, column] = value
                with self.assertRaises(ValueError):
                    validate_inputs(stores, self.hourly)

    def test_empty_store_table_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one row"):
            validate_inputs(self.stores.iloc[0:0], self.hourly.iloc[0:0])

    def test_optional_sales_allow_blank_but_reject_bad_or_negative_values(self):
        stores = self.stores.copy()
        stores["actual_sales"] = stores["actual_sales"].astype(object)
        stores.loc[0, "actual_sales"] = " "
        validated, _ = validate_inputs(stores, self.hourly)
        self.assertTrue(pd.isna(validated.loc[0, "actual_sales"]))

        for column, value in (("actual_sales", "bad"), ("actual_sales", -1), ("competitor_sales", -1)):
            with self.subTest(column=column, value=value):
                stores = self.stores.copy()
                stores[column] = stores[column].astype(object)
                stores.loc[0, column] = value
                with self.assertRaises(ValueError):
                    validate_inputs(stores, self.hourly)

    def test_hour_requires_integer_clock_value_and_matching_keys(self):
        for value in (10.8, -1, 24):
            with self.subTest(hour=value):
                hourly = self.hourly.copy()
                hourly["hour"] = hourly["hour"].astype(float)
                hourly.loc[0, "hour"] = value
                with self.assertRaises(ValueError):
                    validate_inputs(self.stores, hourly)

        orphan = pd.concat(
            [self.hourly, pd.DataFrame([{"store_id": "GHOST", "period": "2026-02", "hour": 10, "entry_traffic": 5}])],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            validate_inputs(self.stores, orphan)


class ConfigContractTests(unittest.TestCase):
    def test_weight_mode_must_be_supported(self):
        with self.assertRaisesRegex(ValueError, "weight_mode"):
            ModelConfig(weight_mode="hyb")

    def test_hybrid_and_smoothing_coefficients_must_be_finite_unit_values(self):
        for field in ("prior_lambda", "ewma_alpha"):
            for value in (-0.01, 1.01, np.nan, np.inf):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    ModelConfig(**{field: value})


class ScoringRegressionTests(unittest.TestCase):
    def test_critic_uses_signed_correlation_conflict(self):
        x = np.linspace(-2.0, 2.0, 20)
        weights = compute_critic_weights(pd.DataFrame({"a": x, "b": x, "c": -x}))
        self.assertAlmostEqual(weights["a"], 0.25, places=6)
        self.assertAlmostEqual(weights["b"], 0.25, places=6)
        self.assertAlmostEqual(weights["c"], 0.50, places=6)

    def test_zero_actual_sales_is_not_replaced_or_logged(self):
        rows = pd.DataFrame(
            {
                "store_id": ["A", "A"],
                "period": ["2026-01", "2026-02"],
                "x_score_raw": [60.0, 60.0],
                "y_score_raw": [60.0, 60.0],
                "sales_achievement_rate": [1.0, 1.0],
                "actual_sales": [1000.0, 0.0],
                "entry_traffic": [100.0, 100.0],
                "conversion_rate": [0.2, 0.2],
                "atv": [100.0, 100.0],
                "mall_traffic": [10000.0, 10000.0],
                "floor_traffic": [5000.0, 5000.0],
                "competitor_sales": [900.0, 900.0],
            }
        )
        scored, _ = _apply_smoothing_quadrant_and_layer3(rows, ModelConfig())
        current = scored[scored["period"] == "2026-02"].iloc[0]
        self.assertEqual(current["sales_proxy"], 0.0)
        self.assertTrue(pd.isna(current["competitor_growth_delta"]))
        self.assertEqual(current["level3_competitor_tag"], "销售额为零(增速不可比)")

    def test_geometric_q1_is_separate_from_star_qualification(self):
        rows = pd.DataFrame(
            {
                "store_id": ["A"],
                "period": ["2026-01"],
                "x_score_raw": [80.0],
                "y_score_raw": [80.0],
                "sales_achievement_rate": [0.85],
                "actual_sales": [1000.0],
                "entry_traffic": [10.0],
                "conversion_rate": [0.2],
                "atv": [100.0],
                "mall_traffic": [1000.0],
                "floor_traffic": [500.0],
                "competitor_sales": [np.nan],
            }
        )
        result, _ = _apply_smoothing_quadrant_and_layer3(rows, ModelConfig())
        row = result.iloc[0]
        self.assertEqual(row["quadrant_code"], "Q1")
        self.assertFalse(row["star_qualified"])
        self.assertIn("未达底线", row["level1_quadrant_tag"])
        self.assertIn("quadrant_intensity_band", result.columns)
        self.assertNotIn("quadrant_confidence", result.columns)

    def test_competitor_sales_do_not_change_axis_scores(self):
        stores, hourly = generate_prestige_beauty_demo_data()
        changed = stores.copy()
        changed["competitor_sales"] = changed["competitor_sales"] * 7
        original_result = evaluate_stores(stores, hourly).results.set_index(["store_id", "period"])
        changed_result = evaluate_stores(changed, hourly).results.set_index(["store_id", "period"])
        pd.testing.assert_series_equal(original_result["x_score"], changed_result["x_score"])
        pd.testing.assert_series_equal(original_result["y_score"], changed_result["y_score"])


class ReportRegressionTests(unittest.TestCase):
    def test_untrusted_store_text_is_inert_in_html_and_q1_counts_split(self):
        stores, hourly = generate_prestige_beauty_demo_data()
        payload = "</script><script>alert(1)</script>"
        stores.loc[stores["store_id"] == "S001", "store_name"] = payload
        latest_period = stores["period"].max()
        gate_row = (stores["store_id"] == "S001") & (stores["period"] == latest_period)
        stores.loc[gate_row, "sales_achievement_rate"] = 0.85
        output = evaluate_stores(stores, hourly)

        with tempfile.TemporaryDirectory() as temp_dir:
            html_path = Path(temp_dir) / "report.html"
            xlsx_path = Path(temp_dir) / "report.xlsx"
            export_html_dashboard(output, html_path)
            export_excel_report(output, xlsx_path)
            html = html_path.read_text(encoding="utf-8")
            self.assertNotIn(payload, html)
            self.assertIn("\\u003c/script", html)
            self.assertIn("escapeHTML", html)
            self.assertIn("star_qualified", html)

            match = re.search(r"const DATA = (.*);\nconst GROUPS = ", html)
            self.assertIsNotNone(match)
            records = json.loads(match.group(1))
            geometric_q1 = [row for row in records if row["q_code"] == "Q1"]
            eligible_q1 = [row for row in geometric_q1 if row["star_qualified"]]
            gated_q1 = [row for row in geometric_q1 if not row["star_qualified"]]
            self.assertTrue(any(row["store_id"] == "S001" for row in gated_q1))

            workbook = load_workbook(xlsx_path, read_only=True, data_only=True)
            summary = list(workbook["四象限汇总统计"].iter_rows(values_only=True))
            summary_counts = {row[0]: row[1] for row in summary[1:]}
            self.assertEqual(summary_counts["Q1_明星标杆店"], len(eligible_q1))
            self.assertEqual(summary_counts["Q1_相对领先(未达底线)"], len(gated_q1))
            workbook.close()


if __name__ == "__main__":
    unittest.main()
