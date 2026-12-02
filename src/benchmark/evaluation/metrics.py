from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def calculate_metrics(
    predictions: DataFrame,
    actual_column: str = "demand",
    prediction_column: str = "prediction",
) -> dict[str, float | None]:
    required = {actual_column, prediction_column}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Prediction data is missing columns: {missing}")

    errors = predictions.select(
        F.col(actual_column).cast("double").alias("_actual"),
        F.col(prediction_column).cast("double").alias("_prediction"),
    )
    summary = errors.agg(
        F.count("*").alias("row_count"),
        F.sqrt(
            F.avg(F.pow(F.col("_actual") - F.col("_prediction"), 2))
        ).alias("rmse"),
        F.avg(F.abs(F.col("_actual") - F.col("_prediction"))).alias("mae"),
        F.sum(F.abs(F.col("_actual") - F.col("_prediction"))).alias(
            "absolute_error_sum"
        ),
        F.sum(F.abs(F.col("_actual"))).alias("actual_sum"),
    ).first()
    if summary["row_count"] == 0:
        raise ValueError("Cannot calculate metrics for an empty test set")

    wape = (
        summary["absolute_error_sum"] / summary["actual_sum"]
        if summary["actual_sum"] not in (None, 0)
        else None
    )
    return {
        "rmse": float(summary["rmse"]),
        "mae": float(summary["mae"]),
        "wape": float(wape) if wape is not None else None,
    }