import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.warehouse.dataframe_utils import (
    assert_no_nulls,
    assert_unique,
    require_columns,
)
from src.warehouse.schema import apply_gold_schema


LOGGER = logging.getLogger(__name__)


class DemandTimeSeriesBuilder:
    def build(
        self,
        fact_sales: DataFrame,
        dim_date: DataFrame,
        dim_product: DataFrame,
        dim_store: DataFrame,
    ) -> DataFrame:
        require_columns(
            fact_sales,
            "fact_sales_daily",
            ["date_key", "product_key", "store_key", "units_sold"],
        )
        require_columns(
            dim_date,
            "dim_date",
            ["date_key", "full_date"],
        )
        require_columns(
            dim_product,
            "dim_product",
            ["product_key", "item_id"],
        )
        require_columns(
            dim_store,
            "dim_store",
            ["store_key", "store_id"],
        )

        if fact_sales.limit(1).count() == 0:
            raise ValueError("fact_sales_daily is empty")
        assert_no_nulls(
            fact_sales,
            "fact_sales_daily",
            ["date_key", "product_key", "store_key", "units_sold"],
        )
        assert_unique(
            fact_sales,
            "fact_sales_daily",
            ["date_key", "product_key", "store_key"],
        )
        assert_no_nulls(dim_date, "dim_date", ["date_key", "full_date"])
        assert_unique(dim_date, "dim_date", ["date_key"])
        assert_unique(dim_date, "dim_date", ["full_date"])
        assert_no_nulls(dim_product, "dim_product", ["product_key", "item_id"])
        assert_unique(dim_product, "dim_product", ["product_key"])
        assert_unique(dim_product, "dim_product", ["item_id"])
        assert_no_nulls(dim_store, "dim_store", ["store_key", "store_id"])
        assert_unique(dim_store, "dim_store", ["store_key"])
        assert_unique(dim_store, "dim_store", ["store_id"])

        if fact_sales.filter(F.col("units_sold") < 0).limit(1).count():
            raise ValueError("fact_sales_daily contains negative demand")

        calendar_bounds = dim_date.agg(
            F.min("full_date").alias("first_date"),
            F.max("full_date").alias("last_date"),
            F.count("*").alias("date_count"),
        ).first()
        if calendar_bounds["date_count"] == 0:
            raise ValueError("dim_date is empty")
        expected_date_count = (
            (calendar_bounds["last_date"] - calendar_bounds["first_date"]).days
            + 1
        )
        if calendar_bounds["date_count"] != expected_date_count:
            raise ValueError("dim_date contains missing calendar dates")

        fact = fact_sales.alias("fact")
        calendar = dim_date.select("date_key", "full_date").alias("calendar")
        products = dim_product.select("product_key", "item_id").alias("product")
        stores = dim_store.select("store_key", "store_id").alias("store")
        mapped = (
            fact.join(
                calendar,
                F.col("fact.date_key") == F.col("calendar.date_key"),
                "left",
            )
            .join(
                products,
                F.col("fact.product_key") == F.col("product.product_key"),
                "left",
            )
            .join(
                stores,
                F.col("fact.store_key") == F.col("store.store_key"),
                "left",
            )
        )
        if mapped.filter(
            F.col("calendar.full_date").isNull()
            | F.col("product.item_id").isNull()
            | F.col("store.store_id").isNull()
        ).limit(1).count():
            raise ValueError(
                "fact_sales_daily contains keys not found in its dimensions"
            )

        demand_by_day = mapped.select(
            F.col("fact.date_key").alias("date_key"),
            F.col("calendar.full_date").alias("date"),
            F.col("fact.store_key").alias("store_key"),
            F.col("store.store_id").alias("store_id"),
            F.col("fact.product_key").alias("product_key"),
            F.col("product.item_id").alias("item_id"),
            F.col("fact.units_sold").cast("double").alias("demand"),
        ).groupBy(
            "date_key",
            "date",
            "store_key",
            "store_id",
            "product_key",
            "item_id",
        ).agg(F.sum("demand").alias("demand"))

        series_ranges = demand_by_day.groupBy(
            "store_key",
            "store_id",
            "product_key",
            "item_id",
        ).agg(
            F.min("date").alias("first_date"),
            F.max("date").alias("last_date"),
        )
        dense_dates = series_ranges.select(
            "store_key",
            "store_id",
            "product_key",
            "item_id",
            F.explode(
                F.sequence(
                    F.col("first_date"),
                    F.col("last_date"),
                    F.expr("INTERVAL 1 DAY"),
                )
            ).alias("date"),
        )
        calendar_dates = dim_date.select(
            "date_key",
            F.col("full_date").alias("date"),
        )
        dense_series = (
            dense_dates.join(calendar_dates, on="date", how="left")
            .join(
                demand_by_day.select(
                    "date",
                    "store_key",
                    "product_key",
                    "demand",
                ),
                on=["date", "store_key", "product_key"],
                how="left",
            )
        )
        missing_dates = dense_series.filter(F.col("demand").isNull()).count()
        if missing_dates:
            LOGGER.warning(
                "Filled %s missing store-product dates with zero demand",
                missing_dates,
            )

        result = dense_series.select(
            "date_key",
            "date",
            "store_key",
            "store_id",
            "product_key",
            "item_id",
            F.coalesce(F.col("demand"), F.lit(0.0)).alias("demand"),
        )
        assert_no_nulls(
            result,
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
        assert_unique(
            result,
            "gold_demand_timeseries",
            ["date_key", "store_key", "product_key"],
        )
        return apply_gold_schema(result, "gold_demand_timeseries")