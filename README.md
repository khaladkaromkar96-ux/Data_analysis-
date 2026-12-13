# FinOpsFlow – dashboard-ready data bundle
- parquet/  : all tables (use for Spark / DuckDB / ClickHouse)
- csv/      : same tables as CSV (Power BI, Superset upload)
- finopsflow.duckdb : all tables + view v_cost_per_premium_user
- finopsflow_pipeline.py : reproducible cleaning + FOCUS normalization + marts + anomaly detection
Run: python finopsflow_pipeline.py  (needs pandas, pyarrow, duckdb, scikit-learn)
Main fact: fact_focus_billing (EffectiveCost_USD). Unit economics: mart_unit_econ_daily/weekly/monthly.
Editable assumption: PREMIUM_WEIGHT = 3.0 (premium vs free user cost weight).
