from datetime import date

import pytest
from pyspark.sql import functions as F

from src.analytics.aggregation import DemandTimeSeriesBuilder
from src.analytics.features import DemandFeatureBuilder
from src.warehouse.schema import GOLD_SCHEMAS


def _dimensions(spark):
    dates = spark.createDataFrame(
        [
            (20110129, date(2011, 1, 29), None, None),
            (20110130, date(2011, 1, 30), "Holiday", None),
            (20110131, date(2011, 1, 31), None, None),
        ],
        ["date_key", "full_date", "event_name_1", "event_name_2"],
    )
    products = spark.createDataFrame(
        [(10, "ITEM_1")],
        ["product_key", "item_id"],
    )
    stores = spark.createDataFrame(
        [(20, "STORE_1")],
        ["store_key", "store_id"],
    )
    return dates, products, stores


def test_demand_timeseries_fills_missing_dates_and_uses_gold_schema(spark):
    dates, products, stores = _dimensions(spark)
    fact_sales = spark.createDataFrame(
        [
            (20110129, 10, 20, 2),
            (20110131, 10, 20, 4),
        ],
        ["date_key", "product_key", "store_key", "units_sold"],
    )

    result = DemandTimeSeriesBuilder().build(
        fact_sales,
        dates,
        products,
        stores,
    ).orderBy("date")
    rows = result.collect()

    assert [row["demand"] for row in rows] == [2.0, 0.0, 4.0]
    assert result.columns == GOLD_SCHEMAS["gold_demand_timeseries"].fieldNames()
    assert result.count() == 3


def test_demand_timeseries_rejects_duplicate_fact_grain(spark):
    dates, products, stores = _dimensions(spark)
    duplicate_fact = spark.createDataFrame(
        [
            (20110129, 10, 20, 2),
            (20110129, 10, 20, 2),
        ],
        ["date_key", "product_key", "store_key", "units_sold"],
    )

    with pytest.raises(ValueError, match="duplicate rows"):
        DemandTimeSeriesBuilder().build(
            duplicate_fact,
            dates,
            products,
            stores,
        )


def test_demand_features_use_only_prior_observations(spark):
    dates, _, _ = _dimensions(spark)
    timeseries = spark.createDataFrame(
        [
            (20110129, date(2011, 1, 29), 20, "STORE_1", 10, "ITEM_1", 1.0),
            (20110130, date(2011, 1, 30), 20, "STORE_1", 10, "ITEM_1", 2.0),
            (20110131, date(2011, 1, 31), 20, "STORE_1", 10, "ITEM_1", 100.0),
        ],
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

    result = DemandFeatureBuilder().build(timeseries, dates)
    last_day = result.filter(F.col("date_key") == 20110131).first()
    holiday = result.filter(F.col("date_key") == 20110130).first()

    assert last_day["Lag_1"] == 2.0
    assert last_day["Rolling_Mean_7"] == 1.5
    assert holiday["IsHoliday"] == 1
    assert holiday["IsWeekend"] == 1
    assert result.columns == GOLD_SCHEMAS["gold_demand_features"].fieldNames()
