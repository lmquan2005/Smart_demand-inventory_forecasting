from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from src.benchmark.data.data_validator import validate_gold_tables


class GoldBenchmarkDataLoader:
    def __init__(self, spark: SparkSession, gold_path: Path):
        self.spark = spark
        self.gold_path = Path(gold_path)

    def load(self) -> DataFrame:
        timeseries_path = self.gold_path / "gold_demand_timeseries"
        features_path = self.gold_path / "gold_demand_features"
        for path in (timeseries_path, features_path):
            if not path.exists():
                raise FileNotFoundError(f"Gold table not found: {path}")

        timeseries = self.spark.read.format("delta").load(str(timeseries_path))
        features = self.spark.read.format("delta").load(str(features_path))
        validate_gold_tables(timeseries, features)

        # The feature Gold table already carries the time-series columns.
        # Avoid joining both large tables for every downstream Spark action.
        return features.select(
            "date_key",
            "date",
            "store_key",
            "store_id",
            "product_key",
            "item_id",
            "demand",
            *[
                column
                for column in features.columns
                if column not in {
                    "date_key",
                    "date",
                    "store_key",
                    "store_id",
                    "product_key",
                    "item_id",
                    "demand",
                }
            ],
        )