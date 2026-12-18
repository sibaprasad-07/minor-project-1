"""AIML Minor Project 1. Exploratory analysis of used-car listings."""
from pathlib import Path
from urllib.request import urlretrieve
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SOURCE = "https://raw.githubusercontent.com/HarshKapadia2/car-details/main/data/car_details_v3.csv"
DATA = Path("cars.csv")
if not DATA.exists():
    urlretrieve(SOURCE, DATA)

# 1. Inspect the source and audit data quality.
raw = pd.read_csv(DATA)
print("Raw dimensions:", raw.shape)
print("Columns and types:\n", raw.dtypes)
print("Sample rows:\n", raw.head().to_string())
print("Missing values:\n", raw.isna().sum())
print("Exact duplicates:", raw.duplicated().sum())

# 2. Normalize labels and remove exact duplicate listings.
clean = raw.copy()
for col in clean.select_dtypes(include=["object", "str"]).columns:
    clean[col] = clean[col].astype("string").str.strip()
for col in ["fuel", "seller_type", "transmission", "owner"]:
    clean[col] = clean[col].str.casefold()
clean = clean.drop_duplicates().copy()

# Convert unit-bearing fields. Mileage in km/kg is not comparable to km/l.
clean["mileage_kmpl"] = pd.to_numeric(
    clean["mileage"].str.extract(r"([\d.]+)\s*kmpl", expand=False), errors="coerce")
clean["engine_cc"] = pd.to_numeric(
    clean["engine"].str.extract(r"([\d.]+)", expand=False), errors="coerce")
clean["power_bhp"] = pd.to_numeric(
    clean["max_power"].str.extract(r"([\d.]+)", expand=False), errors="coerce")
for col in ["mileage_kmpl", "engine_cc", "power_bhp"]:
    clean.loc[clean[col] <= 0, col] = np.nan
for col in ["year", "selling_price", "km_driven", "seats"]:
    clean[col] = pd.to_numeric(clean[col], errors="coerce")
clean.loc[clean["selling_price"] <= 0, "selling_price"] = np.nan
clean.loc[clean["km_driven"] < 0, "km_driven"] = np.nan
clean = clean.drop(columns=["mileage", "engine", "max_power", "torque"])
print("Clean dimensions:", clean.shape)
print("Missing after cleaning:\n", clean.isna().sum())

# 3. Summaries use available values per column; no values are imputed.
numeric = clean.select_dtypes(include="number")
print("Numeric summary:\n", numeric.describe().round(2).to_string())
for col in ["fuel", "transmission", "seller_type", "owner"]:
    print(col, "\n", clean[col].value_counts(dropna=False))
q1, q3 = clean["selling_price"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
outlier_count = int((clean["selling_price"] > upper).sum())
print("Price values above upper IQR fence:", outlier_count, "Fence:", upper)

# 4. Create six labeled figures. High prices remain in the analysis.
charts = Path("cars_charts")
charts.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
def save_chart(fig, filename):
    fig.tight_layout()
    fig.savefig(charts / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)

price = clean["selling_price"].dropna()
fuel_counts = clean["fuel"].value_counts()
trans_medians = clean.groupby("transmission")["selling_price"].median()
year_corr = clean["year"].corr(clean["selling_price"])
km_corr = clean["km_driven"].corr(clean["selling_price"])
correlations = numeric[["year", "selling_price", "km_driven", "mileage_kmpl",
                        "engine_cc", "power_bhp", "seats"]].corr()

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(price / 100000, bins=45, color="#237d88", edgecolor="white")
ax.set(title="Used-car selling prices", xlabel="Price (lakh INR)", ylabel="Listings")
save_chart(fig, "01_price.png")
print(f"Median price is INR {price.median():,.0f}; mean is INR {price.mean():,.0f}.")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(fuel_counts.index.astype(str), fuel_counts.values, color="#237d88")
ax.set(title="Listings by fuel type", xlabel="Fuel", ylabel="Listings")
save_chart(fig, "02_fuel.png")
print(f"{fuel_counts.index[0]} is the most common fuel type.")

fig, ax = plt.subplots(figsize=(7, 4))
groups = [g["selling_price"].dropna() / 100000 for _, g in clean.groupby("transmission")]
ax.boxplot(groups, tick_labels=list(trans_medians.index), showfliers=True)
ax.set_yscale("log")
ax.set(title="Price by transmission", xlabel="Transmission", ylabel="Price (lakh INR, log scale)")
save_chart(fig, "03_transmission.png")
print("Median prices by transmission (INR):", trans_medians.round(0).to_dict())

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(clean["year"], clean["selling_price"] / 100000, s=9, alpha=.25, color="#237d88")
ax.set_yscale("log")
ax.set(title="Manufacture year and price", xlabel="Year", ylabel="Price (lakh INR, log scale)")
save_chart(fig, "04_year.png")
print(f"Year and price Pearson correlation: {year_corr:.3f}.")

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(clean["km_driven"], clean["selling_price"] / 100000, s=9, alpha=.25, color="#237d88")
ax.set_yscale("log")
ax.set(title="Distance driven and price", xlabel="Distance (km)", ylabel="Price (lakh INR, log scale)")
save_chart(fig, "05_distance.png")
print(f"Distance and price Pearson correlation: {km_corr:.3f}.")

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(correlations, vmin=-1, vmax=1, cmap="RdBu")
labels = ["Year", "Price", "Distance", "Mileage", "Engine", "Power", "Seats"]
ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
ax.set_yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{correlations.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
ax.set_title("Pairwise Pearson correlations")
fig.colorbar(im, ax=ax, label="Correlation")
save_chart(fig, "06_correlation.png")
print("Price correlations:", correlations["selling_price"].round(3).to_dict())

# 5. Record evidence for interpretation. Correlation does not establish causation.
summary = {
    "raw_rows": len(raw), "raw_cols": len(raw.columns),
    "clean_rows": len(clean), "clean_cols": len(clean.columns),
    "duplicates": int(raw.duplicated().sum()),
    "raw_missing": raw.isna().sum().to_dict(),
    "clean_missing": clean.isna().sum().to_dict(),
    "median_price": float(price.median()), "mean_price": float(price.mean()),
    "fuel_counts": {str(k):int(v) for k,v in fuel_counts.items()},
    "transmission_medians": {str(k):float(v) for k,v in trans_medians.items()},
    "year_corr": float(year_corr), "km_corr": float(km_corr),
    "power_price_corr": float(correlations.loc["power_bhp", "selling_price"]),
    "engine_price_corr": float(correlations.loc["engine_cc", "selling_price"]),
    "price_upper_fence": float(upper), "price_outliers": outlier_count,
    "price_min": float(price.min()), "price_max": float(price.max()),
    "numeric_summary": numeric.describe().round(2).to_string(),
    "dtypes": raw.dtypes.astype(str).to_dict(),
}
print(json.dumps(summary, indent=2))
print("Findings: compare fuel counts, median prices, transmission medians, "
      "year and distance correlations, and price associations with power and engine size.")
print("Limitations: listing mix, missing values, and other features can confound comparisons.")
Path("cars_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
