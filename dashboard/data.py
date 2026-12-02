import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


def _delta_files(table_path: Path) -> list[str]:
    table_path = table_path.resolve()
    log_path = table_path / "_delta_log"
    logs = sorted(log_path.glob("*.json"))
    if not logs:
        raise FileNotFoundError(f"Delta transaction log not found: {log_path}")

    active_files: dict[str, None] = {}
    for log_file in logs:
        with log_file.open("r", encoding="utf-8") as file:
            for line in file:
                action = json.loads(line)
                added = action.get("add")
                removed = action.get("remove")
                if added:
                    if added.get("deletionVector") is not None:
                        raise ValueError(
                            f"Deletion vectors are not supported in {table_path}"
                        )
                    active_files[added["path"]] = None
                if removed:
                    active_files.pop(removed["path"], None)

    files = []
    for relative_path in active_files:
        parquet_path = table_path.joinpath(
            *PurePosixPath(relative_path).parts
        ).resolve()
        try:
            parquet_path.relative_to(table_path)
        except ValueError as error:
            raise ValueError(
                f"Delta log contains a path outside the table: {relative_path}"
            ) from error
        if not parquet_path.is_file():
            raise FileNotFoundError(
                f"Active Delta data file is missing: {parquet_path}"
            )
        files.append(str(parquet_path))

    if not files:
        raise ValueError(f"Delta table has no active data files: {table_path}")
    return files


def _read_small_table(paths: list[str], columns: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        table = pq.ParquetFile(path).read(columns=columns)
        frames.append(table.to_pandas())
    return pd.concat(frames, ignore_index=True)


def _parquet_date_bounds(paths: list[str], column_name: str) -> tuple[date, date]:
    minimum = None
    maximum = None
    for path in paths:
        metadata = pq.ParquetFile(path).metadata
        column_index = metadata.schema.names.index(column_name)
        for row_group_index in range(metadata.num_row_groups):
            statistics = metadata.row_group(row_group_index).column(
                column_index
            ).statistics
            if statistics is None or not statistics.has_min_max:
                raise ValueError(
                    f"Date statistics are missing for {path}:{column_name}"
                )
            group_minimum = statistics.min
            group_maximum = statistics.max
            if column_name == "date_key":
                min_text = str(group_minimum)
                max_text = str(group_maximum)
                group_minimum = date.fromisoformat(
                    f"{min_text[:4]}-{min_text[4:6]}-{min_text[6:8]}"
                )
                group_maximum = date.fromisoformat(
                    f"{max_text[:4]}-{max_text[4:6]}-{max_text[6:8]}"
                )
            else:
                group_minimum = date.fromisoformat(str(group_minimum)[:10])
                group_maximum = date.fromisoformat(str(group_maximum)[:10])
            minimum = (
                group_minimum
                if minimum is None
                else min(minimum, group_minimum)
            )
            maximum = (
                group_maximum
                if maximum is None
                else max(maximum, group_maximum)
            )

    if minimum is None or maximum is None:
        raise ValueError(f"No date statistics found for {column_name}")
    return minimum, maximum


def _selected_dimensions(
    gold_path: Path,
    categories: tuple[str, ...],
    states: tuple[str, ...],
    stores: tuple[str, ...],
) -> tuple[list[int], list[int], dict[int, str]]:
    products = _read_small_table(
        _delta_files(gold_path / "dim_product"), ["product_key", "cat_id"]
    )
    store_dimension = _read_small_table(
        _delta_files(gold_path / "dim_store"),
        ["store_key", "state_id", "store_id"],
    )

    products = products.loc[products["cat_id"].isin(categories)]
    store_dimension = store_dimension.loc[
        store_dimension["state_id"].isin(states)
        & store_dimension["store_id"].isin(stores)
    ]
    product_categories = dict(
        zip(products["product_key"], products["cat_id"])
    )
    return (
        products["product_key"].tolist(),
        store_dimension["store_key"].tolist(),
        product_categories,
    )


def _filtered_batches(
    paths: list[str],
    columns: list[str],
    product_keys: list[int],
    store_keys: list[int],
) -> Iterator[pd.DataFrame]:
    if not product_keys or not store_keys:
        return

    for path in paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(
            batch_size=1_000_000,
            columns=columns,
        ):
            frame = batch.to_pandas()
            selected = frame.loc[
                frame["product_key"].isin(product_keys)
                & frame["store_key"].isin(store_keys)
            ]
            if not selected.empty:
                yield selected


def load_filter_options(gold_path: Path) -> dict[str, Any]:
    date_files = _delta_files(gold_path / "dim_date")
    product_files = _delta_files(gold_path / "dim_product")
    store_files = _delta_files(gold_path / "dim_store")
    inventory_dates = _parquet_date_bounds(
        _delta_files(gold_path / "fact_inventory_daily"), "date_key"
    )
    forecast_dates = _parquet_date_bounds(
        _delta_files(gold_path / "gold_demand_features"), "date"
    )

    dates = _read_small_table(date_files, ["full_date"])["full_date"]
    dates = pd.to_datetime(dates)
    if dates.empty or dates.isna().all():
        raise ValueError("The Gold date dimension is empty")
    products = _read_small_table(product_files, ["cat_id"])
    stores = _read_small_table(store_files, ["state_id", "store_id"])
    stores = stores.dropna().drop_duplicates().sort_values(
        ["state_id", "store_id"]
    )
    min_date = max(
        dates.min().date(), inventory_dates[0], forecast_dates[0]
    )
    max_date = min(
        dates.max().date(), inventory_dates[1], forecast_dates[1]
    )
    if min_date > max_date:
        raise ValueError(
            "The Gold inventory and forecast tables have no overlapping dates"
        )

    return {
        "min_date": min_date,
        "max_date": max_date,
        "categories": tuple(sorted(products["cat_id"].dropna().unique())),
        "states": tuple(sorted(stores["state_id"].unique())),
        "stores": tuple(stores["store_id"].tolist()),
    }


def load_inventory_daily(
    gold_path: Path,
    start_date: date,
    end_date: date,
    categories: tuple[str, ...],
    states: tuple[str, ...],
    stores: tuple[str, ...],
) -> pd.DataFrame:
    inventory_files = _delta_files(gold_path / "fact_inventory_daily")
    product_keys, store_keys, product_categories = _selected_dimensions(
        gold_path, categories, states, stores
    )
    date_start = int(start_date.strftime("%Y%m%d"))
    date_end = int(end_date.strftime("%Y%m%d"))
    aggregates = []

    for frame in _filtered_batches(
        inventory_files,
        [
            "date_key",
            "product_key",
            "store_key",
            "stockout_flag",
            "lost_sales",
        ],
        product_keys,
        store_keys,
    ):
        frame = frame.loc[frame["date_key"].between(date_start, date_end)].copy()
        if frame.empty:
            continue
        frame["cat_id"] = frame["product_key"].map(product_categories)
        frame["stockout_flag"] = frame["stockout_flag"].fillna(0)
        frame["lost_sales"] = frame["lost_sales"].fillna(0)
        aggregates.append(
            frame.groupby(["date_key", "cat_id"], as_index=False).agg(
                record_count=("stockout_flag", "size"),
                stockout_count=("stockout_flag", "sum"),
                lost_sales=("lost_sales", "sum"),
            )
        )

    columns = [
        "date",
        "cat_id",
        "record_count",
        "stockout_count",
        "lost_sales",
    ]
    if not aggregates:
        return pd.DataFrame(columns=columns)

    result = pd.concat(aggregates, ignore_index=True)
    result = result.groupby(["date_key", "cat_id"], as_index=False)[
        ["record_count", "stockout_count", "lost_sales"]
    ].sum()
    result["date"] = pd.to_datetime(
        result["date_key"].astype(str), format="%Y%m%d"
    )
    return result[columns].sort_values(["date", "cat_id"]).reset_index(drop=True)


def load_forecast_daily(
    gold_path: Path,
    start_date: date,
    end_date: date,
    categories: tuple[str, ...],
    states: tuple[str, ...],
    stores: tuple[str, ...],
) -> pd.DataFrame:
    feature_files = _delta_files(gold_path / "gold_demand_features")
    product_keys, store_keys, _ = _selected_dimensions(
        gold_path, categories, states, stores
    )
    date_start = pd.Timestamp(start_date)
    date_end = pd.Timestamp(end_date)
    aggregates = []

    for frame in _filtered_batches(
        feature_files,
        ["date", "product_key", "store_key", "demand", "Lag_7"],
        product_keys,
        store_keys,
    ):
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.loc[
            frame["date"].between(date_start, date_end)
            & frame["demand"].notna()
            & frame["Lag_7"].notna()
        ].copy()
        if frame.empty:
            continue
        frame["absolute_error_sum"] = (frame["demand"] - frame["Lag_7"]).abs()
        frame["actual_absolute_sum"] = frame["demand"].abs()
        aggregates.append(
            frame.groupby("date", as_index=False).agg(
                observation_count=("demand", "size"),
                actual_demand=("demand", "sum"),
                predicted_demand=("Lag_7", "sum"),
                absolute_error_sum=("absolute_error_sum", "sum"),
                actual_absolute_sum=("actual_absolute_sum", "sum"),
            )
        )

    columns = [
        "date",
        "observation_count",
        "actual_demand",
        "predicted_demand",
        "absolute_error_sum",
        "actual_absolute_sum",
    ]
    if not aggregates:
        return pd.DataFrame(columns=columns)

    result = pd.concat(aggregates, ignore_index=True)
    result = result.groupby("date", as_index=False)[columns[1:]].sum()
    return result.sort_values("date").reset_index(drop=True)


def summarize_forecast(daily: pd.DataFrame) -> tuple[float | None, float | None]:
    if daily.empty:
        return None, None

    error_sum = float(daily["absolute_error_sum"].sum())
    observation_count = int(daily["observation_count"].sum())
    actual_sum = float(daily["actual_absolute_sum"].sum())
    mae = error_sum / observation_count if observation_count else None
    wape = error_sum / actual_sum * 100 if actual_sum else None
    return mae, wape
