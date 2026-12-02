from datetime import date, timedelta

import pytest

from src.benchmark.data.data_validator import validate_gold_tables
from src.benchmark.evaluation.benchmark import DemandBenchmark


def _benchmark_config():
    return {
        "data": {"test_days": 7, "seasonal_period": 7},
        "models": {
            "linear_regression": {
                "feature_columns": ["Lag_7"],
                "max_iter": 20,
                "reg_param": 0.0,
                "elastic_net_param": 0.0,
            }
        },
    }


def test_benchmark_compares_models_on_same_chronological_holdout(spark):
    start = date(2024, 1, 1)
    rows = [
        (
            start + timedelta(days=index),
            float(5 + (index * 2) % 13),
            float(4 + (index * 3) % 11),
        )
        for index in range(40)
    ]
    dataframe = spark.createDataFrame(rows, ["date", "demand", "Lag_7"])

    results = DemandBenchmark().run(
        dataframe=dataframe,
        config=_benchmark_config(),
        run_id="test-run",
        hardware_config='{"cpu":"test"}',
        config_json="{}",
        measurement_method="test",
    )

    assert [row["model"] for row in results] == [
        "seasonal_naive",
        "linear_regression",
    ]
    assert {row["test_rows"] for row in results} == {7}
    assert {row["test_start"] for row in results} == {date(2024, 2, 3)}
    assert {row["test_end"] for row in results} == {date(2024, 2, 9)}
    assert results[0]["training_rows"] == results[1]["training_rows"]
    assert all(row["rmse"] >= 0 and row["mae"] >= 0 for row in results)


def test_gold_validator_rejects_mismatched_demand(spark):
    base = [
        (
            1,
            date(2024, 1, 1),
            10,
            "STORE_1",
            20,
            "ITEM_1",
            3.0,
        )
    ]
    timeseries = spark.createDataFrame(
        base,
        [
            "date_key",
            "date",
            "store_key",
            "store_id",
            "product_key",
            "item_id",
            "demand",
        ],
    )
    feature_columns = [
        "DayOfWeek",
        "Month",
        "Quarter",
        "IsWeekend",
        "IsHoliday",
        "Lag_1",
        "Lag_7",
        "Lag_14",
        "Lag_28",
        "Rolling_Mean_7",
        "Rolling_Mean_14",
        "Rolling_Mean_28",
    ]
    feature_values = [1, 1, 1, 0, 0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    feature_row = list(base[0])
    feature_row[-1] = 4.0
    features = spark.createDataFrame(
        [tuple(feature_row + feature_values)],
        [
            "date_key",
            "date",
            "store_key",
            "store_id",
            "product_key",
            "item_id",
            "demand",
            *feature_columns,
        ],
    )

    with pytest.raises(ValueError, match="different dates or demand"):
        validate_gold_tables(timeseries, features)
