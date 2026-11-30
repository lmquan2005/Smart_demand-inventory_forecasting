from unittest.mock import MagicMock, call

import pytest

from src.pipelines.powerbi_pipeline import PowerBIPipeline, TABLES


def test_exports_both_gold_tables_to_snappy_parquet(tmp_path):
    gold_path = tmp_path / "gold"
    powerbi_path = tmp_path / "powerbi"
    for table_name in TABLES:
        (gold_path / table_name).mkdir(parents=True)

    spark = MagicMock()
    dataframes = [MagicMock(), MagicMock()]
    spark.read.format.return_value.load.side_effect = dataframes
    pipeline = PowerBIPipeline(spark, gold_path, powerbi_path)

    outputs = pipeline.run()

    assert outputs == {
        table_name: str(powerbi_path / table_name)
        for table_name in TABLES
    }
    assert spark.read.format.call_args_list == [
        call("delta"),
        call("delta"),
    ]
    assert spark.read.format.return_value.load.call_args_list == [
        call(str(gold_path / table_name))
        for table_name in TABLES
    ]
    for dataframe, table_name in zip(dataframes, TABLES):
        dataframe.write.format.assert_called_once_with("parquet")
        writer = dataframe.write.format.return_value
        mode_writer = writer.mode
        mode_writer.assert_called_once_with("overwrite")
        options_writer = mode_writer.return_value.option
        options_writer.assert_called_once_with("compression", "snappy")
        options_writer.return_value.save.assert_called_once_with(
            str(powerbi_path / table_name)
        )


def test_missing_gold_table_fails_before_export(tmp_path):
    spark = MagicMock()
    pipeline = PowerBIPipeline(
        spark,
        tmp_path / "gold",
        tmp_path / "powerbi",
    )

    with pytest.raises(FileNotFoundError, match="Gold Delta table"):
        pipeline.run()

    spark.read.format.assert_not_called()
    assert not (tmp_path / "powerbi").exists()
