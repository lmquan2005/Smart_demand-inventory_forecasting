from pyspark.sql import DataFrame
from pyspark.sql import functions as F


KEY_COLUMNS = ["date_key", "store_key", "product_key"]
TIMESERIES_COLUMNS = [
    *KEY_COLUMNS,
    "date",
    "store_id",
    "item_id",
    "demand",
]
FEATURE_COLUMNS = [
    *TIMESERIES_COLUMNS,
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


def _require_columns(dataframe: DataFrame, table_name: str, columns: list[str]):
    missing = sorted(set(columns) - set(dataframe.columns))
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _require_unique(dataframe: DataFrame, table_name: str) -> None:
    duplicate = (
        dataframe.groupBy(*KEY_COLUMNS)
        .count()
        .filter(F.col("count") > 1)
        .limit(1)
        .count()
    )
    if duplicate:
        raise ValueError(
            f"{table_name} contains duplicate rows for key {KEY_COLUMNS}"
        )


def validate_gold_tables(timeseries: DataFrame, features: DataFrame) -> None:
    """Ensure both Gold inputs describe the same valid observation set."""
    _require_columns(timeseries, "gold_demand_timeseries", TIMESERIES_COLUMNS)
    _require_columns(features, "gold_demand_features", FEATURE_COLUMNS)

    for dataframe, table_name in (
        (timeseries, "gold_demand_timeseries"),
        (features, "gold_demand_features"),
    ):
        if dataframe.limit(1).count() == 0:
            raise ValueError(f"{table_name} is empty")
        null_condition = None
        for column in TIMESERIES_COLUMNS:
            condition = F.col(column).isNull()
            null_condition = (
                condition
                if null_condition is None
                else null_condition | condition
            )
        if dataframe.filter(null_condition).limit(1).count():
            raise ValueError(f"{table_name} contains NULL key or demand values")
        if dataframe.filter(F.col("demand") < 0).limit(1).count():
            raise ValueError(f"{table_name} contains negative demand")
        _require_unique(dataframe, table_name)

    time_keys = timeseries.select(*KEY_COLUMNS)
    feature_keys = features.select(*KEY_COLUMNS)
    if time_keys.join(feature_keys, KEY_COLUMNS, "left_anti").limit(1).count():
        raise ValueError(
            "gold_demand_features is missing rows from gold_demand_timeseries"
        )
    if feature_keys.join(time_keys, KEY_COLUMNS, "left_anti").limit(1).count():
        raise ValueError(
            "gold_demand_features contains rows absent from "
            "gold_demand_timeseries"
        )

    time_data = timeseries.select(
        *KEY_COLUMNS,
        F.col("date").alias("timeseries_date"),
        F.col("demand").alias("timeseries_demand"),
    ).alias("t")
    feature_data = features.select(
        *KEY_COLUMNS,
        F.col("date").alias("features_date"),
        F.col("demand").alias("features_demand"),
    ).alias("f")
    mismatched = time_data.join(feature_data, KEY_COLUMNS).filter(
        (F.col("t.timeseries_date") != F.col("f.features_date"))
        | (F.col("t.timeseries_demand") != F.col("f.features_demand"))
    )
    if mismatched.limit(1).count():
        raise ValueError(
            "gold_demand_timeseries and gold_demand_features have "
            "different dates or demand values"
        )
