import logging
from pathlib import Path

from src.common.spark_manager import get_spark


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PATH = PROJECT_ROOT / "dataset" / "processed" / "gold"
POWERBI_PATH = PROJECT_ROOT / "dataset" / "powerbi"
TABLES = (
    "gold_demand_timeseries",
    "gold_demand_features",
)
LOGGER = logging.getLogger(__name__)


class PowerBIPipeline:
    def __init__(
        self,
        spark,
        gold_path: Path = GOLD_PATH,
        powerbi_path: Path = POWERBI_PATH,
    ):
        self.spark = spark
        self.gold_path = Path(gold_path)
        self.powerbi_path = Path(powerbi_path)

    def run(self) -> dict[str, str]:
        missing_tables = [
            self.gold_path / table_name
            for table_name in TABLES
            if not (self.gold_path / table_name).exists()
        ]
        if missing_tables:
            raise FileNotFoundError(
                f"Gold Delta table(s) not found: {missing_tables}"
            )

        self.powerbi_path.mkdir(parents=True, exist_ok=True)
        output_paths: dict[str, str] = {}
        for table_name in TABLES:
            source_path = self.gold_path / table_name
            output_path = self.powerbi_path / table_name
            dataframe = (
                self.spark.read
                .format("delta")
                .load(str(source_path))
            )
            (
                dataframe.write
                .format("parquet")
                .mode("overwrite")
                .option("compression", "snappy")
                .save(str(output_path))
            )
            output_paths[table_name] = str(output_path)
            LOGGER.info(
                "Exported %s from Delta to Parquet: %s",
                table_name,
                output_path,
            )

        return output_paths


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    spark = get_spark()
    try:
        PowerBIPipeline(spark).run()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
