import json
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dashboard.data import (
    _delta_files,
    load_forecast_daily,
    load_inventory_daily,
    summarize_forecast,
)


def _write_delta_table(
    gold_path: Path,
    table_name: str,
    columns: dict[str, pa.Array],
) -> None:
    table_path = gold_path / table_name
    log_path = table_path / "_delta_log"
    log_path.mkdir(parents=True)
    file_name = "part-00000.parquet"
    pq.write_table(pa.table(columns), table_path / file_name)
    (log_path / "00000000000000000000.json").write_text(
        json.dumps({"add": {"path": file_name}}),
        encoding="utf-8",
    )


def test_delta_files_returns_only_the_current_snapshot(tmp_path):
    table_path = tmp_path / "table"
    log_path = table_path / "_delta_log"
    log_path.mkdir(parents=True)

    for name in ("old.parquet", "current.parquet"):
        (table_path / name).touch()

    actions = [
        {"add": {"path": "old.parquet"}},
        {"remove": {"path": "old.parquet"}},
        {"add": {"path": "current.parquet"}},
    ]
    (log_path / "00000000000000000000.json").write_text(
        "\n".join(json.dumps(action) for action in actions),
        encoding="utf-8",
    )

    assert _delta_files(table_path) == [str(table_path / "current.parquet")]


def test_summarize_forecast_weights_mae_and_wape_by_observation():
    daily = pd.DataFrame(
        [
            {
                "observation_count": 3,
                "absolute_error_sum": 3.0,
                "actual_absolute_sum": 20.0,
            },
            {
                "observation_count": 1,
                "absolute_error_sum": 1.0,
                "actual_absolute_sum": 80.0,
            },
        ]
    )

    mae, wape = summarize_forecast(daily)

    assert mae == 1.0
    assert wape == pytest.approx(4.0)


def test_summarize_forecast_marks_empty_or_zero_demand_as_undefined():
    empty = pd.DataFrame(
        columns=[
            "observation_count",
            "absolute_error_sum",
            "actual_absolute_sum",
        ]
    )
    zero_demand = pd.DataFrame(
        [
            {
                "observation_count": 2,
                "absolute_error_sum": 0.0,
                "actual_absolute_sum": 0.0,
            }
        ]
    )

    assert summarize_forecast(empty) == (None, None)
    assert summarize_forecast(zero_demand) == (0.0, None)


def test_delta_files_rejects_paths_outside_the_table(tmp_path):
    table_path = tmp_path / "table"
    log_path = table_path / "_delta_log"
    log_path.mkdir(parents=True)
    (log_path / "00000000000000000000.json").write_text(
        json.dumps({"add": {"path": "../outside.parquet"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="outside the table"):
        _delta_files(table_path)


def test_dashboard_filters_inventory_and_forecast_tables(tmp_path):
    gold_path = tmp_path / "gold"
    _write_delta_table(
        gold_path,
        "dim_product",
        {
            "product_key": pa.array([1, 2], type=pa.int64()),
            "cat_id": pa.array(["FOODS", "HOUSEHOLD"]),
        },
    )
    _write_delta_table(
        gold_path,
        "dim_store",
        {
            "store_key": pa.array([10, 20], type=pa.int64()),
            "state_id": pa.array(["CA", "TX"]),
            "store_id": pa.array(["CA_1", "TX_1"]),
        },
    )
    _write_delta_table(
        gold_path,
        "fact_inventory_daily",
        {
            "date_key": pa.array(
                [20240101, 20240102, 20240101], type=pa.int32()
            ),
            "product_key": pa.array([1, 1, 2], type=pa.int64()),
            "store_key": pa.array([10, 10, 20], type=pa.int64()),
            "stockout_flag": pa.array([1, 0, 1], type=pa.int32()),
            "lost_sales": pa.array([2.0, 0.0, 3.0]),
        },
    )
    _write_delta_table(
        gold_path,
        "gold_demand_features",
        {
            "date": pa.array(
                [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 1)],
                type=pa.date32(),
            ),
            "product_key": pa.array([1, 1, 2], type=pa.int64()),
            "store_key": pa.array([10, 10, 20], type=pa.int64()),
            "demand": pa.array([4.0, 6.0, 7.0]),
            "Lag_7": pa.array([3.0, 2.0, 4.0]),
        },
    )

    inventory = load_inventory_daily(
        gold_path,
        date(2024, 1, 1),
        date(2024, 1, 2),
        ("FOODS",),
        ("CA",),
        ("CA_1",),
    )
    forecast = load_forecast_daily(
        gold_path,
        date(2024, 1, 1),
        date(2024, 1, 2),
        ("FOODS",),
        ("CA",),
        ("CA_1",),
    )

    assert inventory["record_count"].tolist() == [1, 1]
    assert inventory["stockout_count"].tolist() == [1, 0]
    assert forecast["observation_count"].tolist() == [1, 1]
    assert summarize_forecast(forecast) == (2.5, 50.0)
