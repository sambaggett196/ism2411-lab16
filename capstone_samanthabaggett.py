"""
ISM2411 Capstone - Shipments Analysis
Author: Samantha Baggett
Date: 12/06/2026

Business Questions:
1. Which carrier is late most often, and is that true at every warehouse?
2. Where do negative freight costs cluster?
3. How concentrated is order value in the top 10% of shipments, and which categories are most represented in that top 10%?

AI Disclosure:
I used Claude AI while completing this capstone. Claude helped me to identify quality problems in the dataset (mixed date formats, placeholder values, text columns with inconsistent spelling/spacing, and missing values), draft a cleaning plan for my code to follow, and checked my numbers by recomputing them from the clean data file and caught errors.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---- 1. LOAD ----
df = pd.read_csv("data/capstone_shipments.csv")  
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# SHAPE: 5,000 rows x 10 columns
# Ship Date is a string and should be a datetime
# Order Value and Freight Cost are strings and should be floats
# Actual Days is float64 because it has missing values
# Warehouse(126), Actual Days(99), and Ship Date(19) have missing values

# ---- 2. CLEAN -----

# Standardize column names
# Reason: lowercase names without spaces are easier to type consistently
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Mark placeholder dates as missing
# Reason: "TBD", "unknown", and "pending" are not dates, but isnull() does not count them
df["ship_date"] = df["ship_date"].replace(["TBD", "unknown", "pending"], pd.NA)

# Parse ship_date; format = "mixed" reads each values own format
# Reason: the default guesses one format from the first row and would turn real dates into NaT. Assumes slash dates are month first
df["ship_date"] = pd.to_datetime(df["ship_date"], format="mixed", errors="coerce")

# Drop rows with no usable ship date
# Reason: a shipment without a date cannot be placed on a timeline
df = df.dropna(subset=["ship_date"])


# Fix order_value and freight_cost: strip "$" and ",", convert to float
# Reason: text cannot be summed; the minus sign is kept so credits stay negative
for col in ["order_value", "freight_cost"]:
    df[col] = df[col].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)


# Keep negative freight_cost
# Reason: likely credits or refunds, which are real money; flagged so they can be reviewed later
df["freight_credit"] = df["freight_cost"] < 0

# Remove impossible values that describe() reveals
# Reason: units of 9999 is a placeholder someone typed, not a real shipment
df = df[df["units"] != 9999]

# Flag zero-unit shipments instead of dropping them
# Reason: could be cancellations or entry errors; the data cannot tell us which
df["zero_units"] = df["units"] == 0

# Clean text columns: strip spaces, collapse repeated spaces, standardize case, fix misspelling
# Reason: "gulf  parcel", "Gulf Parcel" and "GULF PARCEL" would otherwise be counted as separate carriers
df["carrier"] = (df["carrier"].str.strip().str.replace(r"\s+", " ", regex=True).str.title().replace({ "Costal Express": "Coastal Express" }))
df["product_category"] = df["product_category"].str.strip().str.title()

# Label missing warehouse as "Unknown" rather than filling
# Reason: likely not yet delivered; filling would hide the delivery-time metric
df["actual_days_missing"] = df["actual_days"].isna()
df["warehouse"] = df["warehouse"].fillna("Unknown")

# Remove duplicates
# Reason: exact repeats are assumed to be accidental copies and would double count shipments
df = df.drop_duplicates()

print("Clean shape:", df.shape)
df.info()
print(df.isnull().sum())

# 98 actual_days values remain missing on purpose; they are flagged in actual_days_missing and will be excluded from calculations that require a value.

# ---- 3. DERIVED COLUMNS ----
# Month and quarter of shipment
# Reason: lets later charts group shipments by time period
df["month"] = df["ship_date"].dt.month
df["quarter"] = df["ship_date"].dt.quarter

# # ---- 4. DESCRIPTIVE SUMMARY ----
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nOrder value by warehouse:")
print(df.groupby("warehouse")["order_value"].sum().sort_values(ascending=False))

# ---- 5. BUSINESS QUESTION 1 ----
# Which carrier is late most often, and is that true at every warehouse?
delivered = df[~df["actual_days_missing"]].copy()
delivered["late"] = delivered["actual_days"] > delivered["promised_days"]
late_by_carrier = (delivered.groupby("carrier")["late"].mean()*100).sort_values(ascending=False)

print("\nLate rate by carrier (%):")
print(late_by_carrier.round(1))
print("\nLate rate by carrier and warehouse (%):")
print((delivered.pivot_table(index="carrier", columns="warehouse", values="late")*100).round(0))

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#f54290" if c == late_by_carrier.index[0] else "#42e3f5" for c in late_by_carrier.index]
ax.bar(late_by_carrier.index, late_by_carrier.values, color=colors)
for i, v in enumerate(late_by_carrier.values):
    ax.text(i, v + 0.6, f"{v:.1f}%", ha="center")
ax.set_title("Share of Shipments Delivered Late, by Carrier")
ax.set_xlabel("Carrier")
ax.set_ylabel("Late Shipments (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("charts/late_by_carrier.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Gulf Parcel delivers late 38.5% of the time, which is nearly double the next-worst carrier, and it has the highest late rate at every warehouse. 

# ---- 6. BUSINESS QUESTION 2 ----
# Where do negative freight costs cluster?
credit_rate = (df.groupby("carrier")["freight_credit"].mean()*100).sort_values(ascending=False)
print("\nShare of Shipments with Negative Freight Cost, by Carrier (%):")
print(credit_rate.round(1))
print("\nBy warehouse (%):")
print((df.groupby("warehouse")["freight_credit"].mean()*100).round(1))
print("\nBy quarter (%):")
print((df.groupby("quarter")["freight_credit"].mean()*100).round(1))

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#822bc4" if v > 0 else "#b3b3b3" for v in credit_rate.values]
ax.bar(credit_rate.index, credit_rate.values, color=colors)
for i, v in enumerate(credit_rate.values):
    ax.text(i, v + 0.3, f"{v:.1f}%", ha="center")
ax.set_title("Share of Shipments with Negative Freight Cost, by Carrier")
ax.set_xlabel("Carrier")
ax.set_ylabel("Shipments with a credit (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("charts/negative_freight_by_carrier.png", dpi=150, bbox_inches="tight")
plt.show()

# Findings: All 309 credits come from two carriers, Swift Line Freight (16.3% of its shipments) and Coastal Express (7.4%); Blue Route Logistics and Gulf Parcel have none, which may reflect how those carriers bill rather than real refunds.


# ---- 7. BUSINESS QUESTION 3 ----
# How concentrated is order value in the top 10% of shipments, and which categories are most represented in that top 10%?
cutoff = df["order_value"].quantile(0.9)
top = df[df["order_value"] > cutoff]
share_of_value = top["order_value"].sum() / df["order_value"].sum() * 100
print(f"\n90th percentile of order value: ${cutoff:,.2f}")
print(f"Top Tier: {len(top)} shipments = {share_of_value:.1f}% of total order value")

mix = pd.DataFrame({"Top 10% of Shipments": top["product_category"].value_counts(normalize=True)*100, "All Shipments": df["product_category"].value_counts(normalize=True)*100}).fillna(0).sort_values("Top 10% of Shipments", ascending=False)
print(mix.round(1))

ax = mix.plot(kind="bar", figsize=(8, 5), color=["#0a43bf", "#be2fc8"], width=0.75)
ax.set_title("Product Category Mix: Top 10% of Shipments vs All Shipments")
ax.set_xlabel("Product Category")
ax.set_ylabel("Share of Shipments (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("charts/top10_product_mix.png", dpi=150, bbox_inches="tight")
plt.show()
# Findings: The top 10% of shipments account for 34.6% of total order value, and 60% of that tier is Electronics, which is only 16% of all shipments.

# # ---- 8. SAVE CLEAN DATA ----
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")

