from pyspark.shell import spark

from src.simulation.inventory_simulator import InventorySimulator
from pyspark.sql import functions as F

def main():
    spark.read.format("delta") \
        .load("dataset/processed/gold/benchmark_results") \
        .orderBy("created_at", "model") \
        .show(truncate=False)

if __name__ == "__main__":
    main()