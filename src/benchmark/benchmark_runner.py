import argparse
import json
import logging
import os
import platform
import uuid
from pathlib import Path
from typing import Any

import yaml

from src.benchmark.data.data_loader import GoldBenchmarkDataLoader
from src.benchmark.evaluation.benchmark import DemandBenchmark
from src.benchmark.storage.result_writer import save_results
from src.common.spark_manager import get_spark


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"
MEASUREMENT_METHOD = (
    "Single run using time.perf_counter; fit_seconds covers model fitting; "
    "predict_seconds covers prediction and distributed metric aggregation; "
    "Gold loading and Spark startup are excluded; no warm-up or repetitions."
)
LOGGER = logging.getLogger(__name__)


def _physical_memory_bytes() -> int | None:
    if platform.system() == "Windows":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Unable to read total physical memory")
        return int(status.ullTotalPhys)

    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def _hardware_configuration(spark) -> str:
    hardware = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "physical_memory_bytes": _physical_memory_bytes(),
        "spark_version": spark.version,
        "spark_master": spark.sparkContext.master,
        "spark_driver_memory": spark.conf.get(
            "spark.driver.memory",
            "not reported",
        ),
        "spark_shuffle_partitions": spark.conf.get(
            "spark.sql.shuffle.partitions",
            "not reported",
        ),
    }
    return json.dumps(hardware, sort_keys=True)


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Benchmark config must be a YAML mapping: {config_path}")
    for section in ("paths", "data", "models"):
        if section not in config:
            raise ValueError(f"Benchmark config is missing section: {section}")
    return config


def run_benchmark(config_path: Path = DEFAULT_CONFIG) -> str:
    config_path = Path(config_path).resolve()
    config = _load_config(config_path)
    gold_path = (PROJECT_ROOT / config["paths"]["gold"]).resolve()
    results_path = (PROJECT_ROOT / config["paths"]["results"]).resolve()
    powerbi_results_path = (
        PROJECT_ROOT / config["paths"]["powerbi_results"]
    ).resolve()
    spark = get_spark()
    try:
        hardware_config = _hardware_configuration(spark)
        dataframe = GoldBenchmarkDataLoader(spark, gold_path).load()
        config_json = json.dumps(config, sort_keys=True)
        rows = DemandBenchmark().run(
            dataframe=dataframe,
            config=config,
            run_id=str(uuid.uuid4()),
            hardware_config=hardware_config,
            config_json=config_json,
            measurement_method=MEASUREMENT_METHOD,
        )
        output_path, powerbi_output_path = save_results(
            spark,
            rows,
            results_path,
            powerbi_results_path,
        )
        for row in rows:
            LOGGER.info(
                "%s: RMSE=%.6f MAE=%.6f WAPE=%s fit=%.3fs predict=%.3fs",
                row["model"],
                row["rmse"],
                row["mae"],
                row["wape"],
                row["fit_seconds"],
                row["predict_seconds"],
            )
        LOGGER.info("Benchmark results appended to Gold: %s", output_path)
        LOGGER.info("Power BI Parquet export written to: %s", powerbi_output_path)
        return output_path
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare demand baselines.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to benchmark YAML configuration.",
    )
    arguments = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    run_benchmark(arguments.config)


if __name__ == "__main__":
    main()