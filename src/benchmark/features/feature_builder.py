from pyspark.ml.feature import VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class RegressionFeatureBuilder:
    def __init__(self, feature_columns: list[str]):
        if not feature_columns:
            raise ValueError("Linear regression requires at least one feature")
        self.feature_columns = feature_columns

    def build(self, dataframe: DataFrame) -> DataFrame:
        missing = sorted(set(self.feature_columns) - set(dataframe.columns))
        if missing:
            raise ValueError(f"Missing regression features: {missing}")

        valid = dataframe
        for column in self.feature_columns:
            value = F.col(column).cast("double")
            valid = valid.filter(value.isNotNull() & ~F.isnan(value))

        assembler = VectorAssembler(
            inputCols=self.feature_columns,
            outputCol="features",
            handleInvalid="error",
        )
        return assembler.transform(valid)