from pathlib import Path
from typing import Any

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    DateType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)


RESULT_SCHEMA = StructType([
    StructField("run_id", StringType(), False),
    StructField("model", StringType(), False),
    StructField("train_start", DateType(), False),
    StructField("train_end", DateType(), False),
    StructField("test_start", DateType(), False),
    StructField("test_end", DateType(), False),
    StructField("training_rows", LongType(), False),
    StructField("test_rows", LongType(), False),
    StructField("rmse", DoubleType(), False),
    StructField("mae", DoubleType(), False),
    StructField("wape", DoubleType(), True),
    StructField("fit_seconds", DoubleType(), False),
    StructField("predict_seconds", DoubleType(), False),
    StructField("total_seconds", DoubleType(), False),
    StructField("hardware_config", StringType(), False),
    StructField("measurement_method", StringType(), False),
    StructField("config_json", StringType(), False),
    StructField("created_at", TimestampType(), False),
])


def save_results(
    spark: SparkSession,
    rows: list[dict[str, Any]],
    output_path: Path,
    powerbi_path: Path,
) -> tuple[str, str]:
    if not rows:
        raise ValueError("No benchmark results to save")
    result = spark.createDataFrame(rows, schema=RESULT_SCHEMA)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.write.format("delta").mode("append").save(str(path))

    powerbi_output = Path(powerbi_path)
    powerbi_output.parent.mkdir(parents=True, exist_ok=True)
    (
        spark.read.format("delta")
        .load(str(path))
        .coalesce(1)
        .write.format("parquet")
        .mode("overwrite")
        .option("compression", "snappy")
        .save(str(powerbi_output))
    )
    return str(path), str(powerbi_output)