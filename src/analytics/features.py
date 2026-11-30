from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.warehouse.dataframe_utils import (
    assert_no_nulls,
    assert_unique,
    require_columns,
)
from src.warehouse.schema import apply_gold_schema


class DemandFeatureBuilder:
    def build(
        self,
        demand_timeseries: DataFrame,
        dim_date: DataFrame,
    ) -> DataFrame:
        require_columns(
            demand_timeseries,
            "gold_demand_timeseries",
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
        require_columns(dim_date, "dim_date", ["date_key", "full_date"])
        assert_no_nulls(
            demand_timeseries,
            "gold_demand_timeseries",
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
        if demand_timeseries.limit(1).count() == 0:
            raise ValueError("gold_demand_timeseries is empty")
        assert_unique(
            demand_timeseries,
            "gold_demand_timeseries",
            ["date_key", "store_key", "product_key"],
        )
        assert_no_nulls(dim_date, "dim_date", ["date_key", "full_date"])
        assert_unique(dim_date, "dim_date", ["date_key"])
        assert_unique(dim_date, "dim_date", ["full_date"])

        if demand_timeseries.filter(F.col("demand") < 0).limit(1).count():
            raise ValueError("gold_demand_timeseries contains negative demand")

        series_spans = demand_timeseries.groupBy(
            "store_key",
            "product_key",
        ).agg(
            F.min("date").alias("first_date"),
            F.max("date").alias("last_date"),
            F.count("*").alias("date_count"),
        )
        if series_spans.filter(
            F.col("date_count")
            != F.datediff("last_date", "first_date") + F.lit(1)
        ).limit(1).count():
            raise ValueError(
                "gold_demand_timeseries contains missing dates within a series"
            )

        holiday_columns = [
            column
            for column in ("event_name_1", "event_name_2")
            if column in dim_date.columns
        ]
        calendar_columns = ["date_key", "full_date", *holiday_columns]
        calendar = dim_date.select(*calendar_columns).alias("calendar")
        series = demand_timeseries.alias("series")
        joined = series.join(
            calendar,
            F.col("series.date_key") == F.col("calendar.date_key"),
            "left",
        )
        if joined.filter(
            F.col("calendar.full_date").isNull()
            | (F.col("series.date") != F.col("calendar.full_date"))
        ).limit(1).count():
            raise ValueError(
                "gold_demand_timeseries dates do not match dim_date"
            )

        holiday_condition = None
        for column in holiday_columns:
            has_event = (
                F.col(f"calendar.{column}").isNotNull()
                & (F.trim(F.col(f"calendar.{column}")) != "")
            )
            holiday_condition = (
                has_event
                if holiday_condition is None
                else holiday_condition | has_event
            )
        is_holiday = (
            F.when(holiday_condition, F.lit(1))
            .otherwise(F.lit(0))
            if holiday_condition is not None
            else F.lit(0)
        )

        features = joined.select(
            F.col("series.date_key").alias("date_key"),
            F.col("series.date").alias("date"),
            F.col("series.store_key").alias("store_key"),
            F.col("series.store_id").alias("store_id"),
            F.col("series.product_key").alias("product_key"),
            F.col("series.item_id").alias("item_id"),
            F.col("series.demand").cast("double").alias("demand"),
            F.dayofweek("calendar.full_date").alias("DayOfWeek"),
            F.month("calendar.full_date").alias("Month"),
            F.quarter("calendar.full_date").alias("Quarter"),
            F.when(F.dayofweek("calendar.full_date").isin(1, 7), 1)
            .otherwise(0)
            .alias("IsWeekend"),
            is_holiday.alias("IsHoliday"),
        )

        history = Window.partitionBy("store_key", "product_key").orderBy("date")
        for lag_days in (1, 7, 14, 28):
            features = features.withColumn(
                f"Lag_{lag_days}",
                F.lag("demand", lag_days).over(history).cast("double"),
            )
        for window_days in (7, 14, 28):
            preceding_days = history.rowsBetween(-window_days, -1)
            features = features.withColumn(
                f"Rolling_Mean_{window_days}",
                F.avg("demand").over(preceding_days),
            )
        for window_days in (7, 28):
            preceding_days = history.rowsBetween(-window_days, -1)
            features = features.withColumn(
                f"Rolling_Std_{window_days}",
                F.stddev_samp("demand").over(preceding_days),
            )

        assert_unique(
            features,
            "gold_demand_features",
            ["date_key", "store_key", "product_key"],
        )
        return apply_gold_schema(features, "gold_demand_features")