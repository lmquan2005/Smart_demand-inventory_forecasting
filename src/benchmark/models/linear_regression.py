from pyspark.ml.regression import LinearRegression as SparkLinearRegression
from pyspark.ml.regression import LinearRegressionModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class LinearRegression:
    def __init__(
        self,
        max_iter: int = 100,
        reg_param: float = 0.0,
        elastic_net_param: float = 0.0,
    ):
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        if reg_param < 0:
            raise ValueError("reg_param cannot be negative")
        if not 0 <= elastic_net_param <= 1:
            raise ValueError("elastic_net_param must be between 0 and 1")
        self.estimator = SparkLinearRegression(
            featuresCol="features",
            labelCol="demand",
            predictionCol="prediction",
            maxIter=max_iter,
            regParam=reg_param,
            elasticNetParam=elastic_net_param,
        )
        self.model: LinearRegressionModel | None = None

    def fit(self, dataframe: DataFrame) -> None:
        self.model = self.estimator.fit(dataframe)

    def predict(self, dataframe: DataFrame) -> DataFrame:
        if self.model is None:
            raise RuntimeError("Linear regression must be fitted before predict")
        return self.model.transform(dataframe).withColumn(
            "prediction",
            F.greatest(F.col("prediction"), F.lit(0.0)),
        )