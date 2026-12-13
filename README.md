# FinOpsFlow – dashboard-ready data bundle
- parquet/  : all tables (use for Spark / DuckDB / ClickHouse)
- csv/      : same tables as CSV (Power BI, Superset upload)
- finopsflow.duckdb : all tables + view v_cost_per_premium_user
- finopsflow_pipeline.py : reproducible cleaning + FOCUS normalization + marts + anomaly detection
Run: python finopsflow_pipeline.py  (needs pandas, pyarrow, duckdb, scikit-learn)
Main fact: fact_focus_billing (EffectiveCost_USD). Unit economics: mart_unit_econ_daily/weekly/monthly.
Editable assumption: PREMIUM_WEIGHT = 3.0 (premium vs free user cost weight)
# FinOpsFlow – dashboard-ready data bundle

Cleaned and FOCUS-normalized cloud billing data joined with daily active-user data, ready for dashboards.

## Contents
- parquet/  : all tables (use for Spark / DuckDB / ClickHouse)
- csv/      : same tables as CSV (Power BI, Superset upload)
- finopsflow.duckdb : all tables + view v_cost_per_premium_user
- finopsflow_pipeline.py : reproducible cleaning + FOCUS normalization + marts + anomaly detection

## Quick start
1. Install dependencies: `pip install pandas pyarrow duckdb scikit-learn openpyxl`
2. Run: `python finopsflow_pipeline.py`
3. Open `finopsflow.duckdb` in DuckDB, or load the CSVs into Power BI / Superset.

## Key tables
- Main fact: `fact_focus_billing` (headline metric: `EffectiveCost_USD`)
- Unit economics: `mart_unit_econ_daily`, `mart_unit_econ_weekly`, `mart_unit_econ_monthly`
- Flow diagram: `mart_sankey_links`, `mart_sankey_nodes` (Provider → Service Category → Business Unit → Department)
- Alerts: `anomalies` (upward cost spikes ranked by excess dollars)
- Audit: `data_quality_report` (34 cleaning and reconciliation checks)

## Assumptions
- Editable: `PREMIUM_WEIGHT = 3.0` (one premium user costs as much as three free users)
- Unit economics covers 2026-09-01 to 2026-11-29 only, the window with user data
- `BillingAccountId`, `SubAccount` and `ResourceId` are mapped, not in the source files

## Notes and limitations
- Do not sum `BilledCost` across currencies; use `EffectiveCost_USD`
- Source cost is `Net_Cost_USD`; it is kept as the source of truth
- Billing is sparse (about 1.4 lines per day), so prefer weekly or monthly views
- Data is synthetic and for learning and demo purposes

## Next steps
- Build the Superset / Power BI dashboard on the marts
- Convert the SQL logic into dbt models
- Add a webhook that sends High-severity anomalies to Slack or email
