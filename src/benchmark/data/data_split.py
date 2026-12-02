from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def split_by_time(
    dataframe: DataFrame,
    test_days: int,
) -> tuple[DataFrame, DataFrame]:
    """Use the latest calendar days for testing and earlier dates to train."""
    if not isinstance(test_days, int) or isinstance(test_days, bool) or test_days < 1:
        raise ValueError("test_days must be a positive integer")
    if "date" not in dataframe.columns:
        raise ValueError("Benchmark data is missing required column: date")

    latest_date = dataframe.agg(F.max("date").alias("latest_date")).first()[
        "latest_date"
    ]
    if latest_date is None:
        raise ValueError("Cannot split an empty benchmark dataset")
    test_start = F.date_sub(F.lit(latest_date), test_days - 1)
    train = dataframe.filter(F.col("date") < test_start)
    test = dataframe.filter(F.col("date") >= test_start)
    return train, test