from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class SeasonalNaive:
    def __init__(self, seasonal_period: int = 7):
        if not isinstance(seasonal_period, int) or isinstance(seasonal_period, bool) or seasonal_period < 1:
            raise ValueError("seasonal_period must be a positive integer")
        self.seasonal_period = seasonal_period
        self.lag_column = f"Lag_{seasonal_period}"

    def predict(self, dataframe: DataFrame) -> DataFrame:
        if self.lag_column not in dataframe.columns:
            raise ValueError(
                f"Seasonal naive requires feature column {self.lag_column}"
            )
        return dataframe.withColumn(
            "prediction",
            F.col(self.lag_column).cast("double"),
        )