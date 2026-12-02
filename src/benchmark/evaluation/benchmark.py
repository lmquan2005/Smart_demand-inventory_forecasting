import time
from datetime import datetime, timezone
from typing import Any

from pyspark.sql import DataFrame, functions as F

from src.benchmark.data.data_split import split_by_time
from src.benchmark.evaluation.metrics import calculate_metrics
from src.benchmark.features.feature_builder import RegressionFeatureBuilder
from src.benchmark.models.linear_regression import LinearRegression
from src.benchmark.models.seasonal_naive import SeasonalNaive


class DemandBenchmark:
    def run(
        self,
        dataframe: DataFrame,
        config: dict[str, Any],
        run_id: str,
        hardware_config: str,
        config_json: str,
        measurement_method: str,
    ) -> list[dict[str, Any]]:
        model_config = config["models"]["linear_regression"]
        feature_columns = model_config["feature_columns"]
        seasonal_period = config["data"]["seasonal_period"]
        if f"Lag_{seasonal_period}" not in feature_columns:
            raise ValueError(
                "Regression features must include the seasonal naive lag "
                f"Lag_{seasonal_period} so both models use the same test rows"
            )

        prepared = RegressionFeatureBuilder(feature_columns).build(dataframe)
        train, test = split_by_time(prepared, config["data"]["test_days"])
        train_summary = train.agg(
            F.count("*").alias("row_count"),
            F.min("date").alias("first_date"),
            F.max("date").alias("last_date"),
        ).first()
        test_summary = test.agg(
            F.count("*").alias("row_count"),
            F.min("date").alias("first_date"),
            F.max("date").alias("last_date"),
        ).first()
        if train_summary["row_count"] == 0:
            raise ValueError(
                f"Not enough history before the "
                f"{config['data']['test_days']}-day test period"
            )
        if test_summary["row_count"] == 0:
            raise ValueError("The chronological test period is empty")
        created_at = datetime.now(timezone.utc).replace(tzinfo=None)

        naive = SeasonalNaive(seasonal_period)
        naive_started = time.perf_counter()
        naive_metrics = calculate_metrics(naive.predict(test))
        naive_prediction_seconds = time.perf_counter() - naive_started

        regression = LinearRegression(
            max_iter=model_config["max_iter"],
            reg_param=model_config["reg_param"],
            elastic_net_param=model_config["elastic_net_param"],
        )
        fit_started = time.perf_counter()
        regression.fit(train)
        fit_seconds = time.perf_counter() - fit_started

        prediction_started = time.perf_counter()
        regression_metrics = calculate_metrics(regression.predict(test))
        regression_prediction_seconds = time.perf_counter() - prediction_started

        shared_fields = {
            "run_id": run_id,
            "train_start": train_summary["first_date"],
            "train_end": train_summary["last_date"],
            "test_start": test_summary["first_date"],
            "test_end": test_summary["last_date"],
            "training_rows": train_summary["row_count"],
            "test_rows": test_summary["row_count"],
            "hardware_config": hardware_config,
            "measurement_method": measurement_method,
            "config_json": config_json,
            "created_at": created_at,
        }
        return [
            {
                **shared_fields,
                "model": "seasonal_naive",
                **naive_metrics,
                "fit_seconds": 0.0,
                "predict_seconds": naive_prediction_seconds,
                "total_seconds": naive_prediction_seconds,
            },
            {
                **shared_fields,
                "model": "linear_regression",
                **regression_metrics,
                "fit_seconds": fit_seconds,
                "predict_seconds": regression_prediction_seconds,
                "total_seconds": fit_seconds + regression_prediction_seconds,
            },
        ]