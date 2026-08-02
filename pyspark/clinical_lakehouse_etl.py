"""PySpark ETL: bronze Parquet → silver Delta Lake with SCD Type 2 patients.

Runs on Databricks or locally with delta-spark. The silver patient dimension
tracks demographic history (SCD2: effective_from / effective_to / is_current)
keyed on enterprise_patient_id from the linkage crosswalk.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

SCD2_TRACKED_COLS = ["family_name", "given_name", "birth_date", "gender",
                     "postal_code", "city", "phone"]


def get_spark(app_name: str = "clinical-lakehouse") -> SparkSession:
    builder = (SparkSession.builder.appName(app_name)
               .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
               .config("spark.sql.catalog.spark_catalog",
                       "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
    try:
        from delta import configure_spark_with_delta_pip
        return configure_spark_with_delta_pip(builder).getOrCreate()
    except ImportError:  # on Databricks delta is pre-configured
        return builder.getOrCreate()


def load_bronze(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.parquet(path)


def upsert_patients_scd2(spark: SparkSession, incoming: DataFrame,
                         delta_path: str) -> None:
    """SCD Type 2 merge of golden patient records into the silver dimension."""
    from delta.tables import DeltaTable

    now = datetime.now(timezone.utc).isoformat()
    incoming = (incoming
                .withColumn("effective_from", F.lit(now))
                .withColumn("effective_to", F.lit(None).cast("string"))
                .withColumn("is_current", F.lit(True))
                .withColumn("_hash", F.sha2(F.concat_ws("|", *[
                    F.coalesce(F.col(c).cast("string"), F.lit("")) for c in SCD2_TRACKED_COLS]), 256)))

    if not DeltaTable.isDeltaTable(spark, delta_path):
        incoming.write.format("delta").mode("overwrite").save(delta_path)
        return

    target = DeltaTable.forPath(spark, delta_path)

    # Step 1: expire current rows whose tracked attributes changed
    (target.alias("t")
     .merge(incoming.alias("s"),
            "t.enterprise_patient_id = s.enterprise_patient_id AND t.is_current = true")
     .whenMatchedUpdate(
         condition="t._hash <> s._hash",
         set={"is_current": F.lit(False), "effective_to": F.lit(now)})
     .execute())

    # Step 2: insert new versions (changed) and brand-new patients
    current = (spark.read.format("delta").load(delta_path)
               .filter("is_current = true")
               .select("enterprise_patient_id", F.col("_hash").alias("_cur_hash")))
    to_insert = (incoming.join(current, "enterprise_patient_id", "left")
                 .filter((F.col("_cur_hash").isNull()) | (F.col("_cur_hash") != F.col("_hash")))
                 .drop("_cur_hash"))
    to_insert.write.format("delta").mode("append").save(delta_path)


def write_facts(spark: SparkSession, df: DataFrame, delta_path: str,
                crosswalk: DataFrame, partition_col: str = "source_org") -> None:
    """Append encounters/observations enriched with enterprise_patient_id."""
    enriched = df.join(crosswalk.select("source_org", "local_patient_id",
                                        "enterprise_patient_id"),
                       ["source_org", "local_patient_id"], "left")
    (enriched.write.format("delta").mode("append")
     .partitionBy(partition_col).save(delta_path))


def export_to_snowflake(df: DataFrame, table: str, options: dict) -> None:
    """Push a silver table to the Snowflake reporting layer (Spark connector)."""
    (df.write.format("snowflake").options(**options)
     .option("dbtable", table).mode("overwrite").save())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden-parquet", required=True)
    ap.add_argument("--crosswalk-parquet", required=True)
    ap.add_argument("--encounters-parquet")
    ap.add_argument("--delta-root", default="./delta")
    args = ap.parse_args()

    spark = get_spark()
    golden = load_bronze(spark, args.golden_parquet)
    crosswalk = load_bronze(spark, args.crosswalk_parquet)

    upsert_patients_scd2(spark, golden, f"{args.delta_root}/dim_patient")
    if args.encounters_parquet:
        write_facts(spark, load_bronze(spark, args.encounters_parquet),
                    f"{args.delta_root}/fact_encounter", crosswalk)
    print("Silver Delta tables updated at", args.delta_root)


if __name__ == "__main__":
    main()
