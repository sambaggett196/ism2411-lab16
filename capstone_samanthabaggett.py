"""
ISM2411 Capstone - Shipments Analysis
Author: Samantha Baggett
Date: 12/06/2026

Business Questions:
1.
2.
3.

AI Disclosure:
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
# Reason: could be cancellations or entry erros; the data cannot tell us which
df["zero_units"] = df["units"] == 0

# Clean text columns: strip spaces, collapse repeated spaces, standardize case, fix misspelling
# Reason: "gulf  parcel", "Gulf Parcel" amd "GULF PARCEL" would otherwise be counted as separate carriers
df["carrier"] = (df["carrier"].str.strip().str.replace(r"\s+", " ", regex=True).str.title().replace({ "Costal Express": "Coastal Express" }))
df["product_category"] = df["product_category"].str.strip().str.title()

# Label missing warehouse as "Unknown" rather than filling
# Reason: likely not yet delivered; filling would hide the delivery-time metric
df["actual_days_missing"] = df["actual_days"].isna()

# Remove duplicates
# Reason: exact repeats are assumed to be accidental copies and would double count shipments
df = df.drop_duplicates()

print("Clean shape:", df.shape)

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

# # ---- 5. BUSINESS QUESTION 1 ----
# # [State your question in a comment]
# # [Your analysis code here]
# # [Your chart code here — with title, axis labels, savefig, show]
# # [Write a one-sentence finding in a comment]

# # ---- 6. BUSINESS QUESTION 2 ----
# # [State your question]
# # [Analysis + chart]

# # ---- 7. BUSINESS QUESTION 3 ----
# # [State your question]
# # [Analysis + chart]

# # ---- 8. SAVE CLEAN DATA ----
# df.to_csv("data/clean_data.csv", index=False)
# print("\nCapstone complete. Clean data saved to data/clean_data.csv")
