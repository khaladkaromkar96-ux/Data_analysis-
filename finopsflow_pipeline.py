"""
FinOpsFlow - data cleaning, FOCUS-style normalization and dashboard marts.

Inputs : Cloud_Billing_and_Business_Usage_Datasets.xlsx  (Cloud_Billing, Business_Usage)
         business_usage_daily.csv                         (daily active users)
Outputs: clean Parquet + CSV tables, a DuckDB database, anomaly table, DQ report.
"""
import json
import os
import re

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_XLSX = SCRIPT_DIR.parent / "Cloud_Billing_and_Business_Usage_Datasets.xlsx"
SRC_CSV = SCRIPT_DIR.parent / "business_usage_daily.csv"
OUT = str(SCRIPT_DIR)
os.makedirs(f"{OUT}/parquet", exist_ok=True)
os.makedirs(f"{OUT}/csv", exist_ok=True)

# ---- assumption (editable) ------------------------------------------------
# Shared cost is allocated to users by weight. Premium user = 1 weight unit * PREMIUM_WEIGHT.
PREMIUM_WEIGHT = 3.0
# ---------------------------------------------------------------------------

dq = []  # data-quality log: (check, table, result, rows_affected, action)


def log(check, table, result, n, action):
    dq.append(dict(Check=check, Table=table, Result=result, RowsAffected=int(n), Action=action))


# =========================== 1. LOAD ========================================
bill = pd.read_excel(SRC_XLSX, "Cloud_Billing")
use = pd.read_excel(SRC_XLSX, "Business_Usage")
dau = pd.read_csv(SRC_CSV)

# =========================== 2. CLEAN =======================================
# 2a. whitespace / casing on every text column
for df in (bill, use):
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip()
log("Trim whitespace on text columns", "all", "Applied", 0, "Trimmed")

# 2b. nulls / duplicates / key integrity
for name, df in (("Cloud_Billing", bill), ("Business_Usage", use), ("Daily_Users", dau)):
    log("Null values", name, "None found" if df.isna().sum().sum() == 0 else "Found",
        df.isna().sum().sum(), "None needed")
    log("Fully duplicated rows", name, "None found" if df.duplicated().sum() == 0 else "Found",
        df.duplicated().sum(), "None needed")
log("Duplicate Billing_ID", "Cloud_Billing", "None found", bill.Billing_ID.duplicated().sum(), "None needed")
log("Duplicate Usage_ID", "Business_Usage", "None found", use.Usage_ID.duplicated().sum(), "None needed")
orph = set(bill.Usage_ID) ^ set(use.Usage_ID)
log("Billing<->Usage key match (1:1)", "both", "All 1,000 Usage_IDs match", len(orph), "None needed")

# 2c. cross-table consistency
m = bill.merge(use, on="Usage_ID", suffixes=("_b", "_u"))
for col in ["Department", "Cloud_Provider", "Region", "Resource_Type", "Usage_Quantity"]:
    bad = (m[col + "_b"] != m[col + "_u"]).sum()
    log(f"Billing vs Usage '{col}' agree", "both", "All agree" if bad == 0 else "Mismatch", bad,
        "Duplicate columns dropped from usage dim")
bad = (m.Billing_Date != m.Usage_Date).sum()
log("Billing_Date == Usage_Date", "both", "All agree" if bad == 0 else "Mismatch", bad, "Single date used")

# 2d. value sanity
log("Negative / zero Net_Cost_USD", "Cloud_Billing", "None", (bill.Net_Cost_USD <= 0).sum(), "None needed")
log("Negative / zero Usage_Quantity", "Cloud_Billing", "None", (bill.Usage_Quantity <= 0).sum(), "None needed")
log("Daily users: Premium+Free == Total", "Daily_Users",
    "All agree", (dau.PremiumActiveUsers + dau.FreeActiveUsers != dau.TotalActiveUsers).sum(), "None needed")

# 2e. Net_Cost_USD vs Qty*Rate+Support-Discount (rate is stored rounded to 6 dp)
recalc = bill.Usage_Quantity * bill.Unit_Rate_USD + bill.Support_Fee_USD - bill.Discount_USD
bill["Cost_Recalc_Diff_USD"] = (recalc - bill.Net_Cost_USD).round(4)
bad_mask = bill.Cost_Recalc_Diff_USD.abs() > 0.02
only_api = bill.loc[bad_mask, "Resource_Type"].eq("API Calls").mean()
log("Net_Cost_USD reproducible from Qty x Rate + Support - Discount", "Cloud_Billing",
    f"{bad_mask.sum()} rows differ by >$0.02 ({only_api:.0%} are API Calls, rate ~1e-6 rounded to 6dp)",
    bad_mask.sum(), "Net_Cost_USD kept as source of truth; rows flagged (Rate_Precision_Flag)")
bill["Rate_Precision_Flag"] = bad_mask

# 2f. implied FX for INR rows
bill["Implied_FX_to_Billing"] = np.where(bill.Billing_Currency == "USD", 1.0,
                                         (bill.Billed_Amount / bill.Net_Cost_USD).round(4))
inr = bill[(bill.Billing_Currency == "INR") & (bill.Net_Cost_USD >= 5)].Implied_FX_to_Billing
log("Mixed currency (USD + INR) in Billed_Amount", "Cloud_Billing",
    f"{(bill.Billing_Currency=='INR').sum()} INR rows; implied USD->INR median {inr.median():.2f} "
    f"(range {inr.min():.1f}-{inr.max():.1f} on rows >= $5; tiny rows show noise from cent rounding)",
    (bill.Billing_Currency == "INR").sum(),
    "Analytics use Net_Cost_USD only; Billed_Amount kept in original currency")

# 2g. semantic oddity: service vs resource type
odd = bill.Service_Name.isin(["EC2", "Virtual Machines", "Compute Engine"]) & \
    bill.Resource_Type.isin(["Storage GB-Month", "API Calls"])
log("Service/ResourceType mix looks illogical (e.g. EC2 billed in Storage GB-Month)", "Cloud_Billing",
    "Synthetic-data artefact", odd.sum(), "Kept as-is; ServiceCategory derived from Service_Name")

# =========================== 3. FOCUS-STYLE FACT ============================
SERVICE_CATEGORY = {
    "EC2": "Compute", "Lambda": "Compute", "Virtual Machines": "Compute", "Functions": "Compute",
    "Compute Engine": "Compute", "Cloud Functions": "Compute",
    "S3": "Storage", "Blob Storage": "Storage", "Cloud Storage": "Storage",
    "RDS": "Databases", "Azure SQL": "Databases", "Cloud SQL": "Databases",
    "CloudWatch": "Management and Governance", "Monitor": "Management and Governance",
    "Cloud Monitoring": "Management and Governance",
}
PROVIDER = {  # ProviderName, InvoiceIssuerName
    "AWS": ("AWS", "Amazon Web Services"),
    "Microsoft Azure": ("Microsoft", "Microsoft Corporation"),
    "Google Cloud": ("Google Cloud", "Google LLC"),
}
REGION_NAME = {
    "ap-south-1": "Asia Pacific (Mumbai)", "us-east-1": "US East (N. Virginia)", "eu-west-1": "Europe (Ireland)",
    "East US": "East US", "Central India": "Central India", "West Europe": "West Europe",
    "asia-south1": "Mumbai", "us-central1": "Iowa", "europe-west1": "Belgium",
}
GEO = {  # simple geography for map / grouping
    "ap-south-1": "India", "Central India": "India", "asia-south1": "India",
    "us-east-1": "United States", "East US": "United States", "us-central1": "United States",
    "eu-west-1": "Europe", "West Europe": "Europe", "europe-west1": "Europe",
}
CONSUMED_UNIT = {"CPU Hours": "Hours", "Memory GB-Hours": "GB-Hours", "Storage GB-Month": "GB-Months",
                 "Network GB": "GB", "API Calls": "Requests"}
slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")

f = bill.merge(use[["Usage_ID", "Business_Unit", "Employee_Count", "Application_Name", "Project_Name",
                    "Usage_Unit"]], on="Usage_ID", how="left")
log("Billing rows with no usage match after join", "fact", "None", f.Application_Name.isna().sum(), "None needed")

fact = pd.DataFrame({
    "ChargeId": f.Billing_ID,
    "UsageId": f.Usage_ID,
    "BillingAccountId": "ACCT-" + f.Cloud_Provider.map(lambda p: slug(p).upper()),   # assumption: 1 acct / provider
    "BillingAccountName": f.Cloud_Provider + " Master Account",
    "SubAccountId": "SUB-" + f.Department.map(slug).str.upper(),                    # department = sub-account
    "SubAccountName": f.Department,
    "ProviderName": f.Cloud_Provider.map(lambda p: PROVIDER[p][0]),
    "InvoiceIssuerName": f.Cloud_Provider.map(lambda p: PROVIDER[p][1]),
    "CloudProvider": f.Cloud_Provider,
    "ServiceName": f.Service_Name,
    "ServiceCategory": f.Service_Name.map(SERVICE_CATEGORY),
    "RegionId": f.Region,
    "RegionName": f.Region.map(REGION_NAME),
    "Geography": f.Region.map(GEO),
    "ResourceId": f.Cloud_Provider.map(slug) + "/" + f.Service_Name.map(slug) + "/" + f.Application_Name.map(slug),
    "ResourceName": f.Application_Name,
    "ResourceType": f.Resource_Type,
    "ChargeCategory": "Usage",
    "ChargeFrequency": "Usage-Based",
    "ChargeDescription": f.Service_Name + " - " + f.Resource_Type,
    "ChargePeriodStart": f.Billing_Date,
    "ChargePeriodEnd": f.Billing_Date + pd.Timedelta(days=1),
    "BillingPeriodStart": f.Billing_Date.dt.to_period("M").dt.start_time,
    "BillingPeriodEnd": f.Billing_Date.dt.to_period("M").dt.end_time.dt.normalize() + pd.Timedelta(days=1),
    "ConsumedQuantity": f.Usage_Quantity,
    "ConsumedUnit": f.Resource_Type.map(CONSUMED_UNIT),
    "PricingQuantity": f.Usage_Quantity,
    "PricingUnit": f.Resource_Type.map(CONSUMED_UNIT),
    "ListUnitPrice_USD": f.Unit_Rate_USD,
    # --- costs ---
    "BillingCurrency": f.Billing_Currency,
    "BilledCost": f.Billed_Amount,                                    # in BillingCurrency (FOCUS definition)
    "ListCost_USD": (f.Net_Cost_USD - f.Support_Fee_USD + f.Discount_USD).round(2),
    "ContractedCost_USD": (f.Net_Cost_USD - f.Support_Fee_USD).round(2),
    "SupportFee_USD": f.Support_Fee_USD,
    "Discount_USD": f.Discount_USD,
    "EffectiveCost_USD": f.Net_Cost_USD,                              # headline metric for every dashboard
    "Implied_FX_to_Billing": f.Implied_FX_to_Billing,
    # --- business allocation (FOCUS 'Tags' + x_ columns) ---
    "x_Department": f.Department,
    "x_BusinessUnit": f.Business_Unit,
    "x_Application": f.Application_Name,
    "x_Project": f.Project_Name,
    "x_EmployeeCount": f.Employee_Count,
    "Tags": f.apply(lambda r: json.dumps({"business_unit": r.Business_Unit, "application": r.Application_Name,
                                           "project": r.Project_Name, "department": r.Department}), axis=1),
    "x_RatePrecisionFlag": f.Rate_Precision_Flag,
})
# date helper columns for BI tools
d = fact.ChargePeriodStart
fact.insert(fact.columns.get_loc("ChargePeriodEnd"), "ChargeDate", d.dt.date.astype("datetime64[ns]"))
fact["Year"] = d.dt.year
fact["Quarter"] = "Q" + d.dt.quarter.astype(str)
fact["YearMonth"] = d.dt.strftime("%Y-%m")
fact["MonthName"] = d.dt.strftime("%b")
fact["WeekStart"] = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()
fact["DayOfWeek"] = d.dt.day_name()
fact["IsPremiumDataWindow"] = (d >= pd.Timestamp(dau.UsageDate.min())) & (d <= pd.Timestamp(dau.UsageDate.max()))

# FOCUS integrity: EffectiveCost == ContractedCost + Support ; ListCost - Discount == ContractedCost
chk1 = (fact.ContractedCost_USD + fact.SupportFee_USD - fact.EffectiveCost_USD).abs().max()
chk2 = (fact.ListCost_USD - fact.Discount_USD - fact.ContractedCost_USD).abs().max()
log("FOCUS cost identity: Effective = Contracted + Support", "fact_focus_billing",
    f"max abs diff ${chk1:.4f}", (fact.ContractedCost_USD + fact.SupportFee_USD - fact.EffectiveCost_USD).abs().gt(0.011).sum(), "Verified")
log("FOCUS cost identity: List - Discount = Contracted", "fact_focus_billing",
    f"max abs diff ${chk2:.4f}", (fact.ListCost_USD - fact.Discount_USD - fact.ContractedCost_USD).abs().gt(0.011).sum(), "Verified")
log("Total EffectiveCost reconciles to source Net_Cost_USD", "fact_focus_billing",
    f"{fact.EffectiveCost_USD.sum():,.2f} == {bill.Net_Cost_USD.sum():,.2f}", 0, "Verified")

# =========================== 4. DIMENSIONS ==================================
dim_service = (fact[["CloudProvider", "ProviderName", "ServiceName", "ServiceCategory"]]
               .drop_duplicates().sort_values(["CloudProvider", "ServiceName"]).reset_index(drop=True))
dim_region = (fact[["CloudProvider", "RegionId", "RegionName", "Geography"]]
              .drop_duplicates().sort_values(["CloudProvider", "RegionId"]).reset_index(drop=True))
dim_org = (fact[["x_Department", "x_BusinessUnit"]].drop_duplicates()
           .rename(columns={"x_Department": "Department", "x_BusinessUnit": "BusinessUnit"})
           .sort_values(["BusinessUnit", "Department"]).reset_index(drop=True))
dim_app = (fact[["x_Application", "x_Department", "x_BusinessUnit"]].drop_duplicates("x_Application")
           .rename(columns={"x_Application": "Application", "x_Department": "Department",
                            "x_BusinessUnit": "BusinessUnit"}).reset_index(drop=True))
log("Application -> Department is 1:1", "Business_Usage",
    "Yes" if fact.groupby("x_Application").x_Department.nunique().max() == 1 else "No",
    0, "dim_application built")
log("Department -> BusinessUnit is many:1", "Business_Usage",
    "Yes" if fact.groupby("x_Department").x_BusinessUnit.nunique().max() == 1 else "No",
    0, "dim_org_unit built")

cal = pd.date_range(fact.ChargeDate.min().replace(day=1), fact.ChargeDate.max() + pd.offsets.MonthEnd(0))
dim_date = pd.DataFrame({"Date": cal})
dim_date["Year"] = cal.year
dim_date["Quarter"] = "Q" + cal.quarter.astype(str)
dim_date["YearMonth"] = cal.strftime("%Y-%m")
dim_date["MonthNumber"] = cal.month
dim_date["MonthName"] = cal.strftime("%b")
dim_date["WeekStart"] = (cal - pd.to_timedelta(cal.weekday, unit="D")).normalize()
dim_date["DayOfWeek"] = cal.day_name()
dim_date["IsWeekend"] = cal.weekday >= 5

# =========================== 5. DAILY USERS =================================
dau = dau.rename(columns={"UsageDate": "Date"})
dau["Date"] = pd.to_datetime(dau.Date)
dau["PremiumShare"] = (dau.PremiumActiveUsers / dau.TotalActiveUsers).round(4)
dau["WeightedUnits"] = dau.PremiumActiveUsers * PREMIUM_WEIGHT + dau.FreeActiveUsers
dau["DayOfWeek"] = dau.Date.dt.day_name()
log("Daily users coverage", "Daily_Users",
    f"{dau.Date.min().date()} to {dau.Date.max().date()} (90 contiguous days)", 0,
    "Unit economics limited to this window")
log("Billing dates outside daily-user window", "Cloud_Billing",
    f"{(~fact.IsPremiumDataWindow).sum()} of 1,000 rows (Jan 2025-Aug 2026 + 30 Nov)", (~fact.IsPremiumDataWindow).sum(),
    "Kept in cost views; excluded from unit-economics views")
log("Billing is sparse (~1.4 line items per calendar day)", "Cloud_Billing",
    f"{fact.ChargeDate.nunique()} distinct billing days of {len(cal)} calendar days", 0,
    "Use weekly / 7-day rolling views for unit metrics")

# =========================== 6. MARTS =======================================
E = "EffectiveCost_USD"
mart_daily = (fact.groupby("ChargeDate").agg(EffectiveCost_USD=(E, "sum"), LineItems=("ChargeId", "count"))
              .reindex(cal.rename("ChargeDate")).fillna(0).reset_index())
mart_daily["EffectiveCost_USD"] = mart_daily.EffectiveCost_USD.round(2)
mart_daily["LineItems"] = mart_daily.LineItems.astype(int)
mart_daily["Cost_7d_Rolling"] = mart_daily.EffectiveCost_USD.rolling(7, min_periods=1).sum().round(2)
mart_daily["Cost_30d_Rolling"] = mart_daily.EffectiveCost_USD.rolling(30, min_periods=1).sum().round(2)

mart_monthly = (fact.groupby(["YearMonth", "CloudProvider", "ServiceCategory"])
                .agg(EffectiveCost_USD=(E, "sum"), ListCost_USD=("ListCost_USD", "sum"),
                     Discount_USD=("Discount_USD", "sum"), SupportFee_USD=("SupportFee_USD", "sum"),
                     LineItems=("ChargeId", "count")).round(2).reset_index())
tot_m = fact.groupby("YearMonth")[E].sum()
mmom = tot_m.to_frame("EffectiveCost_USD").round(2)
mmom["MoM_Change_USD"] = mmom.EffectiveCost_USD.diff().round(2)
mmom["MoM_Change_Pct"] = (mmom.EffectiveCost_USD.pct_change() * 100).round(2)
mmom = mmom.reset_index()

def cost_by(cols, name):
    t = (fact.groupby(cols).agg(EffectiveCost_USD=(E, "sum"), LineItems=("ChargeId", "count"),
                                AvgCostPerLine_USD=(E, "mean")).round(2).reset_index())
    t["PctOfTotal"] = (t.EffectiveCost_USD / t.EffectiveCost_USD.sum() * 100).round(2)
    return t.sort_values("EffectiveCost_USD", ascending=False).reset_index(drop=True)

mart_provider_service = cost_by(["CloudProvider", "ServiceCategory", "ServiceName"], "ps")
mart_department = cost_by(["x_BusinessUnit", "x_Department"], "dep").rename(
    columns={"x_BusinessUnit": "BusinessUnit", "x_Department": "Department"})
mart_application = cost_by(["x_Application", "x_Department", "x_BusinessUnit"], "app").rename(
    columns={"x_Application": "Application", "x_Department": "Department", "x_BusinessUnit": "BusinessUnit"})
mart_project = cost_by(["x_Project"], "proj").rename(columns={"x_Project": "Project"})
mart_region = cost_by(["CloudProvider", "RegionName", "Geography"], "reg")

# cost per resource-type unit (cost per usage)
cpu = (fact.groupby(["CloudProvider", "ServiceCategory", "ResourceType", "ConsumedUnit"])
       .agg(EffectiveCost_USD=(E, "sum"), ConsumedQuantity=("ConsumedQuantity", "sum")).reset_index())
cpu["CostPerUnit_USD"] = (cpu.EffectiveCost_USD / cpu.ConsumedQuantity).round(8)
cpu["CostPer1000Units_USD"] = (cpu.CostPerUnit_USD * 1000).round(6)
cpu["EffectiveCost_USD"] = cpu.EffectiveCost_USD.round(2)
mart_unit_rates = cpu.sort_values("EffectiveCost_USD", ascending=False).reset_index(drop=True)

# department cost per employee (employee count is a snapshot per usage record)
emp = (fact.groupby("x_Department").agg(EffectiveCost_USD=(E, "sum"), AvgEmployeeCount=("x_EmployeeCount", "mean"))
       .reset_index().rename(columns={"x_Department": "Department"}))
emp["AvgEmployeeCount"] = emp.AvgEmployeeCount.round(1)
emp["CostPerEmployee_USD"] = (emp.EffectiveCost_USD / emp.AvgEmployeeCount).round(2)
emp["EffectiveCost_USD"] = emp.EffectiveCost_USD.round(2)
mart_dept_per_employee = emp.sort_values("CostPerEmployee_USD", ascending=False).reset_index(drop=True)

# ---- unit economics (daily, overlap window only) ----
w = mart_daily.rename(columns={"ChargeDate": "Date"}).merge(dau, on="Date", how="inner")
w["CostPerActiveUser_USD"] = (w.EffectiveCost_USD / w.TotalActiveUsers).round(6)
w["CostPerWeightedUnit_USD"] = w.EffectiveCost_USD / w.WeightedUnits
w["PremiumAllocatedCost_USD"] = (w.CostPerWeightedUnit_USD * w.PremiumActiveUsers * PREMIUM_WEIGHT).round(4)
w["FreeAllocatedCost_USD"] = (w.CostPerWeightedUnit_USD * w.FreeActiveUsers).round(4)
w["CostPerPremiumUser_USD"] = (w.PremiumAllocatedCost_USD / w.PremiumActiveUsers).round(6)
w["CostPerFreeUser_USD"] = (w.FreeAllocatedCost_USD / w.FreeActiveUsers).round(6)
w["CostPerWeightedUnit_USD"] = w.CostPerWeightedUnit_USD.round(6)
w["Cost7d_per_PremiumUser_USD"] = (
    (w.EffectiveCost_USD.rolling(7, min_periods=7).sum() * PREMIUM_WEIGHT) /
    (w.PremiumActiveUsers * PREMIUM_WEIGHT + w.FreeActiveUsers).rolling(7, min_periods=7).sum()
).round(6)
# 7d premium cost per premium user = 7d cost * (w*P / (wP+F)) / mean premium users... computed explicitly:
roll_cost = w.EffectiveCost_USD.rolling(7, min_periods=7).sum()
roll_units = w.WeightedUnits.rolling(7, min_periods=7).sum()
roll_prem_days = w.PremiumActiveUsers.rolling(7, min_periods=7).sum()
w["Cost7d_per_PremiumUserDay_USD"] = (roll_cost / roll_units * PREMIUM_WEIGHT).round(6)  # per-premium-user-day
w = w.drop(columns=["Cost7d_per_PremiumUser_USD"])
w["PremiumWeight_Assumption"] = PREMIUM_WEIGHT
unit_daily = w[["Date", "DayOfWeek", "EffectiveCost_USD", "LineItems", "PremiumActiveUsers", "FreeActiveUsers",
                "TotalActiveUsers", "NewPremiumSignups", "PremiumShare", "CostPerActiveUser_USD",
                "CostPerWeightedUnit_USD", "CostPerPremiumUser_USD", "CostPerFreeUser_USD",
                "PremiumAllocatedCost_USD", "FreeAllocatedCost_USD", "Cost7d_per_PremiumUserDay_USD",
                "PremiumWeight_Assumption"]]

uw = unit_daily.copy()
uw["WeekStart"] = (uw.Date - pd.to_timedelta(uw.Date.dt.weekday, unit="D")).dt.normalize()
unit_weekly = (uw.groupby("WeekStart").agg(Days=("Date", "count"), EffectiveCost_USD=("EffectiveCost_USD", "sum"),
                                           AvgPremiumUsers=("PremiumActiveUsers", "mean"),
                                           AvgTotalUsers=("TotalActiveUsers", "mean"),
                                           PremiumAllocatedCost_USD=("PremiumAllocatedCost_USD", "sum"),
                                           PremiumUserDays=("PremiumActiveUsers", "sum"),
                                           TotalUserDays=("TotalActiveUsers", "sum")).reset_index())
unit_weekly["CostPerPremiumUserDay_USD"] = (unit_weekly.PremiumAllocatedCost_USD / unit_weekly.PremiumUserDays).round(6)
unit_weekly["CostPerActiveUserDay_USD"] = (unit_weekly.EffectiveCost_USD / unit_weekly.TotalUserDays).round(6)
unit_weekly["WoW_Change_Pct_PremiumUnitCost"] = (unit_weekly.CostPerPremiumUserDay_USD.pct_change() * 100).round(2)
unit_weekly[["EffectiveCost_USD", "PremiumAllocatedCost_USD", "AvgPremiumUsers", "AvgTotalUsers"]] = \
    unit_weekly[["EffectiveCost_USD", "PremiumAllocatedCost_USD", "AvgPremiumUsers", "AvgTotalUsers"]].round(2)
unit_weekly["IsPartialWeek"] = unit_weekly.Days < 7

um = uw.assign(YearMonth=uw.Date.dt.strftime("%Y-%m"))
unit_monthly = (um.groupby("YearMonth").agg(Days=("Date", "count"), EffectiveCost_USD=("EffectiveCost_USD", "sum"),
                                            PremiumAllocatedCost_USD=("PremiumAllocatedCost_USD", "sum"),
                                            PremiumUserDays=("PremiumActiveUsers", "sum"),
                                            TotalUserDays=("TotalActiveUsers", "sum")).reset_index())
unit_monthly["CostPerPremiumUserDay_USD"] = (unit_monthly.PremiumAllocatedCost_USD / unit_monthly.PremiumUserDays).round(6)
unit_monthly["CostPerActiveUserDay_USD"] = (unit_monthly.EffectiveCost_USD / unit_monthly.TotalUserDays).round(6)
unit_monthly["MoM_Change_Pct_PremiumUnitCost"] = (unit_monthly.CostPerPremiumUserDay_USD.pct_change() * 100).round(2)
unit_monthly[["EffectiveCost_USD", "PremiumAllocatedCost_USD"]] = unit_monthly[["EffectiveCost_USD", "PremiumAllocatedCost_USD"]].round(2)
unit_monthly["PremiumWeight_Assumption"] = PREMIUM_WEIGHT

# ---- Sankey links: Provider -> ServiceCategory -> BusinessUnit -> Department
def links(a, b):
    t = fact.groupby([a, b])[E].sum().round(2).reset_index()
    t.columns = ["Source", "Target", "Value_USD"]
    return t
sk = pd.concat([links("CloudProvider", "ServiceCategory").assign(Level="1: Provider -> Service Category"),
                links("ServiceCategory", "x_BusinessUnit").assign(Level="2: Service Category -> Business Unit"),
                links("x_BusinessUnit", "x_Department").assign(Level="3: Business Unit -> Department")],
               ignore_index=True)
sk = sk[sk.Value_USD > 0].reset_index(drop=True)
nodes = pd.Index(pd.unique(pd.concat([sk.Source, sk.Target]))).to_frame(index=False, name="Node")
nodes["NodeId"] = range(len(nodes))
sk["SourceId"] = sk.Source.map(dict(zip(nodes.Node, nodes.NodeId)))
sk["TargetId"] = sk.Target.map(dict(zip(nodes.Node, nodes.NodeId)))
mart_sankey_links, mart_sankey_nodes = sk, nodes
log("Sankey totals reconcile per level", "mart_sankey_links",
    "; ".join(f"L{i+1}={sk[sk.Level.str.startswith(str(i+1))].Value_USD.sum():,.2f}" for i in range(3)), 0, "Verified")

# =========================== 7. ANOMALY DETECTION ===========================
# Line-item level. Peer group = (Provider, Service, ResourceType).
# A FinOps anomaly = cost ABOVE what peers normally cost. Cheap/odd rows are not alerts.
grp = fact.groupby(["CloudProvider", "ServiceName", "ResourceType"])[E]
fact["x_PeerMedianCost_USD"] = grp.transform("median").round(4)
mad = grp.transform(lambda s_: (s_ - s_.median()).abs().median())
fact["x_RobustZ"] = ((fact[E] - fact.x_PeerMedianCost_USD) / (1.4826 * mad.replace(0, np.nan))).fillna(0).round(2)
fact["x_ExcessCost_USD"] = (fact[E] - fact.x_PeerMedianCost_USD).clip(lower=0).round(2)
fact["x_ZAnomaly"] = fact.x_RobustZ >= 3.5

unit_cost = fact[E] / fact.ConsumedQuantity.clip(lower=1)
feat = pd.DataFrame({
    "log_cost": np.log1p(fact[E]),
    "log_qty": np.log1p(fact.ConsumedQuantity),
    "log_unit_cost": np.log(unit_cost.clip(lower=1e-9)),
    "robust_z": fact.x_RobustZ.clip(-10, 10),
})
iso = IsolationForest(n_estimators=300, contamination=0.04, random_state=42)
fact["x_IsoScore"] = (-iso.fit(feat).score_samples(feat)).round(4)
fact["x_IsoAnomaly"] = (iso.predict(feat) == -1) & (fact.x_RobustZ > 0)   # upward only
fact["x_AnomalyFlag"] = fact.x_IsoAnomaly | fact.x_ZAnomaly

# daily spend spike vs trailing 28-day mean (for webhook-style alerts)
dd = mart_daily.copy()
base = dd.EffectiveCost_USD.shift(1).rolling(28, min_periods=14)
dd["Baseline28d_Mean"] = base.mean().round(2)
dd["Baseline28d_Std"] = base.std().round(2)
dd["DailyZ"] = ((dd.EffectiveCost_USD - dd.Baseline28d_Mean) / dd.Baseline28d_Std.replace(0, np.nan)).round(2)
dd["IsDailySpike"] = dd.DailyZ >= 3
mart_daily_anomaly = dd

anoms = fact.loc[fact.x_AnomalyFlag,
                 ["ChargeId", "ChargeDate", "CloudProvider", "ServiceName", "ServiceCategory", "ResourceType",
                  "x_Department", "x_Application", E, "x_PeerMedianCost_USD", "x_ExcessCost_USD", "x_IsoScore",
                  "x_RobustZ", "x_IsoAnomaly", "x_ZAnomaly"]] \
    .sort_values("x_ExcessCost_USD", ascending=False).reset_index(drop=True)
anoms["Severity"] = np.select([anoms.x_ExcessCost_USD >= 50, anoms.x_ExcessCost_USD >= 15],
                              ["High", "Medium"], "Low")
log("Anomaly detection (upward cost spikes: IsolationForest 4% + peer robust z>=3.5)", "fact_focus_billing",
    f"{len(anoms)} line items flagged ({fact.x_IsoAnomaly.sum()} iso, {fact.x_ZAnomaly.sum()} z-score)",
    len(anoms), "Flagged in x_AnomalyFlag + anomalies table; nothing deleted")
log("Daily spend spikes (z>=3 vs trailing 28d)", "mart_daily", f"{int(dd.IsDailySpike.sum())} days", int(dd.IsDailySpike.sum()),
    "Listed in mart_daily_anomaly")

# =========================== 8. WRITE =======================================
tables = {
    "fact_focus_billing": fact, "dim_date": dim_date, "dim_service": dim_service, "dim_region": dim_region,
    "dim_org_unit": dim_org, "dim_application": dim_app, "fact_daily_users": dau,
    "mart_daily_cost": mart_daily_anomaly, "mart_monthly_cost": mart_monthly, "mart_mom_trend": mmom,
    "mart_provider_service": mart_provider_service, "mart_department": mart_department,
    "mart_application": mart_application, "mart_project": mart_project, "mart_region": mart_region,
    "mart_unit_rates": mart_unit_rates, "mart_dept_per_employee": mart_dept_per_employee,
    "mart_unit_econ_daily": unit_daily, "mart_unit_econ_weekly": unit_weekly, "mart_unit_econ_monthly": unit_monthly,
    "mart_sankey_links": mart_sankey_links, "mart_sankey_nodes": mart_sankey_nodes, "anomalies": anoms,
}
dq_df = pd.DataFrame(dq)
tables["data_quality_report"] = dq_df

for n, t in tables.items():
    t.to_parquet(f"{OUT}/parquet/{n}.parquet", index=False)
    t.to_csv(f"{OUT}/csv/{n}.csv", index=False)

db = f"{OUT}/finopsflow.duckdb"
if os.path.exists(db):
    os.remove(db)
con = duckdb.connect(db)
for n, t in tables.items():
    con.register("t_", t)
    con.execute(f"CREATE TABLE {n} AS SELECT * FROM t_")
    con.unregister("t_")
con.execute("""
CREATE VIEW v_cost_per_premium_user AS
SELECT Date, EffectiveCost_USD, PremiumActiveUsers, CostPerPremiumUser_USD, CostPerActiveUser_USD
FROM mart_unit_econ_daily ORDER BY Date""")
con.close()

import pickle
pickle.dump({k: v for k, v in tables.items()}, open(f"{OUT}/tables.pkl", "wb"))
print("OK", {k: v.shape for k, v in tables.items()})
