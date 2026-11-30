import logging
from pathlib import Path

from src.analytics.aggregation import DemandTimeSeriesBuilder
from src.analytics.features import DemandFeatureBuilder
from src.common.spark_manager import get_spark


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PATH = PROJECT_ROOT / "dataset" / "processed" / "gold"
LOGGER = logging.getLogger(__name__)


class AnalyticsPipeline:
    def __init__(self, spark, gold_path: Path = GOLD_PATH):
        self.spark = spark
        self.gold_path = Path(gold_path)
        self.timeseries_builder = DemandTimeSeriesBuilder()
        self.feature_builder = DemandFeatureBuilder()

    def read_gold(self, table_name: str):
        path = self.gold_path / table_name
        if not path.exists():
            raise FileNotFoundError(path)
        return self.spark.read.format("delta").load(str(path))

    def write_gold(self, dataframe, table_name: str) -> None:
        path = self.gold_path / table_name
        (
            dataframe.write
            .format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .save(str(path))
        )
        LOGGER.info("Written Gold table: %s", table_name)

    def run(self) -> dict:
        fact_sales = self.read_gold("fact_sales_daily")
        dim_date = self.read_gold("dim_date")
        dim_product = self.read_gold("dim_product")
        dim_store = self.read_gold("dim_store")

        timeseries = self.timeseries_builder.build(
            fact_sales,
            dim_date,
            dim_product,
            dim_store,
        )
        self.write_gold(timeseries, "gold_demand_timeseries")

        persisted_timeseries = self.read_gold("gold_demand_timeseries")
        features = self.feature_builder.build(persisted_timeseries, dim_date)
        self.write_gold(features, "gold_demand_features")

        output_paths = {
            table_name: str(self.gold_path / table_name)
            for table_name in (
                "gold_demand_timeseries",
                "gold_demand_features",
            )
        }
        LOGGER.info("Analytics pipeline completed: %s", output_paths)
        return output_paths


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    spark = get_spark()
    try:
        AnalyticsPipeline(spark).run()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
