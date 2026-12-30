from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
cells=[]

def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md(r'''
# 💎 Diamond Dynamics: Price Prediction and Market Segmentation

**Google Colab capstone | Beginner-friendly, end-to-end solution**

This notebook follows the uploaded assignment brief and supplied `diamonds.csv`. It covers data cleaning, exploratory data analysis (EDA), outlier/skewness review, feature engineering and selection, five machine-learning regressors, a TensorFlow/Keras artificial neural network (ANN), K-Means segmentation, elbow/silhouette analysis, PCA visualization, evaluation metrics, saved model files, and the Streamlit app artifacts.

## What you will submit

1. This executed notebook (`Diamond_Dynamics_Colab.ipynb`) with charts, tables, metrics, and explanations visible.
2. The `app.py` Streamlit web application.
3. The `artifacts/` folder created by the final cells, containing the trained models, cluster profiles, and evaluation results.
4. `diamonds.csv`, `requirements.txt`, `README.md`, and `.gitignore` in one GitHub repository.

> **Important modeling decision:** the assignment suggests `price per carat = price / carat`. This is useful for EDA and cluster interpretation, but it contains the target (`price`). Using it as a prediction input would leak the answer. We calculate it only for analysis and exclude it from all prediction features.

### Currency convention

The dataset's `price` column is in USD. For a reproducible assignment run, this project uses a **fixed rate of 1 USD = ₹92.88**, based on the cited market reference for **26 December 2026**. Change the `USD_TO_INR` constant if your instructor specifies another rate. This is a fixed modeling assumption, not a live conversion API. Source: [USD/INR 2026 rate history](https://www.exchangerates.org.uk/USD-INR-spot-exchange-rates-history-2026.html).
''')

md('''## 1. Set up the environment

Google Colab provides most data-science libraries. This cell installs the app/plotting dependencies and installs TensorFlow only if it is missing. It is safe to re-run.''')
code(r'''
import importlib.util
import subprocess
import sys

# Install only packages missing from the current Colab runtime.
required_packages = {
    "streamlit": "streamlit",
    "plotly": "plotly",
    "seaborn": "seaborn",
    "joblib": "joblib",
}
for import_name, pip_name in required_packages.items():
    if importlib.util.find_spec(import_name) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
if importlib.util.find_spec("tensorflow") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tensorflow"])
print("Environment dependencies are ready.")
''')

md('''## 2. Import libraries and set reproducible constants

A fixed random seed makes train/test splitting, sampled plots, and clustering reproducible as far as the underlying libraries allow.''')
code(r'''
import os
# Limit nested BLAS/OpenMP threads so fits remain responsive in hosted notebook runtimes.
for thread_var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[thread_var] = "2"
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import tensorflow as tf

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
sns.set_theme(style="whitegrid", context="notebook")

PROJECT_DIR = Path.cwd()
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
FIGURE_DIR = ARTIFACT_DIR / "figures"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

USD_TO_INR = 92.88  # Fixed, documented reference rate as of 2026-12-26.
print("Project folder:", PROJECT_DIR)
print("Artifacts folder:", ARTIFACT_DIR)
print("USD to INR rate used:", USD_TO_INR)
print("TensorFlow version:", tf.__version__)
''')

md('''## 3. Load the supplied dataset

The notebook searches the current folder and one-level subfolders first. If it cannot find `diamonds.csv`, it prompts you to upload the file. **Use the `diamonds.csv` supplied with the assignment** rather than a different dataset.''')
code(r'''
from pathlib import Path

possible_paths = [Path("diamonds.csv"), Path("/content/diamonds.csv")]
possible_paths.extend(Path.cwd().glob("*/diamonds.csv"))
data_path = next((p for p in possible_paths if p.exists()), None)

if data_path is None:
    try:
        from google.colab import files
        print("Upload the supplied diamonds.csv file when the file picker opens.")
        uploaded = files.upload()
        data_path = Path(next(iter(uploaded))) if uploaded else None
    except Exception:
        data_path = None

if data_path is None or not data_path.exists():
    raise FileNotFoundError("Could not find diamonds.csv. Put it beside this notebook or upload it when prompted.")

raw_df = pd.read_csv(data_path)
print(f"Loaded: {data_path}")
print(f"Rows: {raw_df.shape[0]:,} | Columns: {raw_df.shape[1]}")
display(raw_df.head())
''')

md('''## 4. Understand the data before changing it

The expected source schema has 53,940 rows and 10 columns. `price` is the USD target. The physical measurements (`carat`, `depth`, `table`, `x`, `y`, `z`) and quality attributes (`cut`, `color`, `clarity`) are the inputs.''')
code(r'''
print("Shape:", raw_df.shape)
print("\nColumn names:")
print(raw_df.columns.tolist())
print("\nData types and non-null counts:")
raw_df.info()
print("\nMissing values by column:")
display(raw_df.isna().sum().rename("missing_count").to_frame())
print("\nExact duplicate rows:", int(raw_df.duplicated().sum()))
print("\nNumeric summary:")
display(raw_df.describe().T)
''')

md('''## 5. Clean the data and create target/analysis columns

Cleaning choices:

- Remove exact duplicate records.
- Trim whitespace in categorical text.
- Turn zero or negative `x`, `y`, and `z` measurements into missing values; replace missing numeric values with the column median and missing categories with the most frequent value.
- Remove records without a valid positive target price or carat weight.
- Convert the USD price into INR using the fixed rate above.
- Keep plausible high-value diamonds rather than blindly deleting valid observations just because they are IQR outliers.
''')
code(r'''
expected_columns = {"carat", "cut", "color", "clarity", "depth", "table", "price", "x", "y", "z"}
missing_columns = expected_columns - set(raw_df.columns)
if missing_columns:
    raise ValueError(f"The supplied file is missing required columns: {sorted(missing_columns)}")

clean_df = raw_df.copy()
rows_before = len(clean_df)
clean_df.columns = [str(c).strip().lower() for c in clean_df.columns]
clean_df = clean_df.drop_duplicates().reset_index(drop=True)

categorical_source = ["cut", "color", "clarity"]
for col in categorical_source:
    clean_df[col] = clean_df[col].astype("string").str.strip()

# A physical dimension of zero or less is invalid; mark it missing before imputation.
for col in ["x", "y", "z"]:
    clean_df.loc[clean_df[col] <= 0, col] = np.nan

# Remove rows that cannot be used as supervised price targets.
clean_df = clean_df.loc[(clean_df["price"] > 0) & (clean_df["carat"] > 0)].copy()

numeric_source = ["carat", "depth", "table", "price", "x", "y", "z"]
for col in numeric_source:
    clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    clean_df[col] = clean_df[col].fillna(clean_df[col].median())
for col in categorical_source:
    clean_df[col] = clean_df[col].fillna(clean_df[col].mode(dropna=True).iloc[0])

clean_df["price_inr"] = clean_df["price"] * USD_TO_INR
clean_df = clean_df.reset_index(drop=True)

cleaning_report = pd.DataFrame({
    "measure": ["Rows before cleaning", "Exact duplicates removed", "Rows after cleaning", "Missing cells after cleaning", "Invalid dimensions imputed"],
    "value": [rows_before, int(raw_df.duplicated().sum()), len(clean_df), int(clean_df.isna().sum().sum()), int((raw_df[["x", "y", "z"]] <= 0).sum().sum())]
})
display(cleaning_report)
print("Cleaned data shape:", clean_df.shape)
print("Target column created: price_inr (INR)")
''')

md('''## 6. Feature engineering

We add the three requested features—volume, dimension ratio, and carat category. We also use log-transformed physical measurements to reduce right-skew in predictors. `price_per_carat` is calculated only for descriptive analysis because it uses the target price.''')
code(r'''
def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with features available at prediction time plus analysis-only price_per_carat."""
    out = frame.copy()
    out["volume"] = out["x"] * out["y"] * out["z"]
    out["dimension_ratio"] = (out["x"] + out["y"]) / (2 * out["z"].replace(0, np.nan))
    out["dimension_ratio"] = out["dimension_ratio"].replace([np.inf, -np.inf], np.nan)
    out["dimension_ratio"] = out["dimension_ratio"].fillna(out["dimension_ratio"].median())
    out["carat_category"] = np.select(
        [out["carat"] < 0.5, out["carat"] <= 1.5],
        ["Light", "Medium"],
        default="Heavy",
    )
    for col in ["carat", "x", "y", "z"]:
        out[f"{col}_log1p"] = np.log1p(out[col].clip(lower=0))
    if "price" in out.columns:
        out["price_per_carat"] = out["price"] / out["carat"].replace(0, np.nan)
    return out

featured_df = add_engineered_features(clean_df)
engineered_columns = ["volume", "dimension_ratio", "carat_category", "carat_log1p", "x_log1p", "y_log1p", "z_log1p"]
display(featured_df[["carat", "x", "y", "z", *engineered_columns, "price_per_carat"]].head())
print("Price-per-carat is for analysis only and is deliberately not a predictor.")
''')

md('''## 7. EDA: distributions of price, carat, and dimensions

The raw distributions help identify skewness and implausible measurements. Prices are shown in both USD and INR where useful.''')
code(r'''
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
plot_specs = [
    ("price", "Price (USD)"),
    ("carat", "Carat weight"),
    ("x", "Length x (mm)"),
    ("y", "Width y (mm)"),
    ("z", "Depth z (mm)"),
    ("price_inr", "Price (INR)"),
]
for ax, (col, title) in zip(axes.flat, plot_specs):
    sns.histplot(clean_df[col], bins=50, kde=True, color="steelblue", ax=ax)
    ax.set_title(title)
    if col in ["price", "price_inr"]:
        ax.set_yscale("log")
        ax.set_ylabel("Count (log scale)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "01_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 8. EDA: categorical counts for cut, color, and clarity''')
code(r'''
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col in zip(axes, ["cut", "color", "clarity"]):
    order = clean_df[col].value_counts().index
    sns.countplot(data=clean_df, x=col, order=order, color="steelblue", ax=ax)
    ax.set_title(f"Count by {col.title()}")
    ax.tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "02_categorical_counts.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 9. EDA: price variation by carat, cut, color, and clarity

Boxplots show the spread, median, and potential outliers. For large data, the categorical boxplots use a deterministic sample for speed and readability.''')
code(r'''
plot_sample = clean_df.sample(n=min(12000, len(clean_df)), random_state=SEED)
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
sns.boxplot(data=plot_sample, x="carat", y="price_inr", ax=axes[0, 0], showfliers=False)
axes[0, 0].set_title("Price by carat (sample; fliers hidden for readability)")
sns.boxplot(data=plot_sample, x="cut", y="price_inr", ax=axes[0, 1], showfliers=False)
axes[0, 1].set_title("Price by cut")
axes[0, 1].tick_params(axis="x", rotation=25)
sns.boxplot(data=plot_sample, x="color", y="price_inr", ax=axes[1, 0], showfliers=False)
axes[1, 0].set_title("Price by color")
sns.boxplot(data=plot_sample, x="clarity", y="price_inr", ax=axes[1, 1], showfliers=False)
axes[1, 1].set_title("Price by clarity")
axes[1, 1].tick_params(axis="x", rotation=25)
for ax in axes.flat:
    ax.set_ylabel("Price (INR)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "03_price_boxplots.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 10. EDA: numerical correlation heatmap''')
code(r'''
numeric_for_corr = ["carat", "depth", "table", "x", "y", "z", "volume", "dimension_ratio", "price", "price_inr"]
plt.figure(figsize=(12, 8))
sns.heatmap(featured_df[numeric_for_corr].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap for numeric features")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "04_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 11. EDA: scatterplot matrix / pairwise relationships

`sns.pairplot()` can be expensive on the entire dataset, so this view uses a seeded sample of up to 1,500 diamonds. This affects only the visualization, not model training.''')
code(r'''
pair_columns = ["carat", "x", "y", "z", "price_inr"]
pair_sample = clean_df[pair_columns].sample(n=min(1500, len(clean_df)), random_state=SEED)
pair_grid = sns.pairplot(pair_sample, corner=True, plot_kws={"alpha": 0.35, "s": 14, "color": "steelblue"}, diag_kws={"bins": 30, "color": "steelblue"})
pair_grid.fig.suptitle("Pairwise relationships: carat, dimensions, and INR price", y=1.02)
pair_grid.fig.savefig(FIGURE_DIR / "05_pairplot.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 12. EDA: carat versus price with a regression line''')
code(r'''
reg_sample = clean_df[["carat", "price_inr"]].sample(n=min(8000, len(clean_df)), random_state=SEED)
plt.figure(figsize=(9, 6))
sns.regplot(data=reg_sample, x="carat", y="price_inr", scatter_kws={"alpha": 0.18, "s": 16}, line_kws={"color": "red"})
plt.title("Carat versus price (INR) with linear trend")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "06_carat_price_regression.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 13. EDA: average prices by cut, color, and clarity''')
code(r'''
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col in zip(axes, ["cut", "color", "clarity"]):
    avg = clean_df.groupby(col, observed=False)["price_inr"].mean().sort_values(ascending=False)
    sns.barplot(x=avg.index.astype(str), y=avg.values, color="steelblue", ax=ax)
    ax.set_title(f"Average price by {col.title()}")
    ax.set_ylabel("Average price (INR)")
    ax.tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "07_average_price_by_category.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 14. Outlier checks and skewness handling

The IQR rule flags a point below `Q1 - 1.5 × IQR` or above `Q3 + 1.5 × IQR`. We report these counts and visualize boxplots. **Do not automatically delete every flagged diamond:** many high-carat or high-price stones are genuine cases, and dropping them would bias the pricing task. Instead, invalid zero dimensions are repaired and the strongly skewed target and physical measurements are handled with `log1p` features / a log-transformed training target. Metrics are converted back to INR for interpretation.''')
code(r'''
outlier_rows = []
for col in ["carat", "price", "x", "y", "z"]:
    q1, q3 = clean_df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (clean_df[col] < lower) | (clean_df[col] > upper)
    outlier_rows.append({"feature": col, "Q1": q1, "Q3": q3, "IQR": iqr,
                         "lower_fence": lower, "upper_fence": upper,
                         "IQR_flagged_count": int(mask.sum()),
                         "IQR_flagged_pct": float(mask.mean() * 100)})
outlier_summary = pd.DataFrame(outlier_rows)
display(outlier_summary.round(3))
outlier_summary.to_csv(ARTIFACT_DIR / "iqr_outlier_summary.csv", index=False)

fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for ax, col in zip(axes, ["carat", "price", "x", "y", "z"]):
    sns.boxplot(y=clean_df[col], ax=ax, showfliers=True)
    ax.set_title(f"IQR view: {col}")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "08_iqr_boxplots.png", dpi=150, bbox_inches="tight")
plt.show()

skew_rows = []
for col in ["price", "carat", "x", "y", "z"]:
    original_skew = clean_df[col].skew()
    transformed_skew = np.log1p(clean_df[col].clip(lower=0)).skew()
    skew_rows.append({"feature": col, "skew_before": original_skew, "skew_after_log1p": transformed_skew})
skewness_summary = pd.DataFrame(skew_rows)
display(skewness_summary.round(3))
skewness_summary.to_csv(ARTIFACT_DIR / "skewness_summary.csv", index=False)
''')

md('''## 15. Define model inputs and create a held-out test set

We use an 80/20 split, as requested. The target is `price_inr`. All transformations, encoders, scalers, and feature selection are fit using training data only; the test set stays unseen until evaluation.

The selected model inputs contain physical measurements, engineered features, and quality categories. Target-derived `price`, `price_inr`, and `price_per_carat` are **not** input features.''')
code(r'''
NUMERIC_FEATURES = ["carat", "depth", "table", "x", "y", "z", "volume", "dimension_ratio",
                    "carat_log1p", "x_log1p", "y_log1p", "z_log1p"]
CATEGORICAL_FEATURES = ["cut", "color", "clarity", "carat_category"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

model_df = add_engineered_features(clean_df)
X = model_df[MODEL_FEATURES].copy()
y = model_df["price_inr"].astype(float).copy()
assert "price_per_carat" not in X.columns and "price" not in X.columns and "price_inr" not in X.columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED
)
print(f"Training rows: {len(X_train):,}")
print(f"Testing rows:  {len(X_test):,}")
print(f"Input columns: {len(MODEL_FEATURES)} raw features before one-hot encoding")
''')

md('''## 16. Encode, scale, and select features using feature importance

- Numeric columns: median imputation and standard scaling.
- Categorical columns: most-frequent imputation and one-hot encoding (no artificial ranking is imposed on cut/color/clarity categories).
- Feature selection: an `ExtraTreesRegressor` ranks encoded inputs by importance; the top 75% are selected. This is fit using training rows only.
''')
code(r'''
def make_preprocessor(numeric_features, categorical_features):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )

price_preprocessor = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
X_train_encoded = price_preprocessor.fit_transform(X_train)
X_test_encoded = price_preprocessor.transform(X_test)
encoded_feature_names = price_preprocessor.get_feature_names_out()

# Feature selection target is log-price to reduce the effect of a long right tail.
y_train_log = np.log1p(y_train.to_numpy())
selector_model = ExtraTreesRegressor(
    n_estimators=80, max_features=0.9, min_samples_leaf=2,
    n_jobs=2, random_state=SEED
)
selector_model.fit(X_train_encoded, y_train_log)
feature_importances = selector_model.feature_importances_
n_selected = max(10, int(np.ceil(0.75 * len(encoded_feature_names))))
selected_indices = np.sort(np.argsort(feature_importances)[-n_selected:])
selected_feature_names = encoded_feature_names[selected_indices].tolist()

X_train_selected = np.asarray(X_train_encoded[:, selected_indices], dtype=np.float32)
X_test_selected = np.asarray(X_test_encoded[:, selected_indices], dtype=np.float32)

feature_importance_df = pd.DataFrame({
    "encoded_feature": encoded_feature_names,
    "importance": feature_importances,
}).sort_values("importance", ascending=False).reset_index(drop=True)
display(feature_importance_df.head(20).round(5))
feature_importance_df.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)

plt.figure(figsize=(10, 7))
sns.barplot(data=feature_importance_df.head(15), x="importance", y="encoded_feature", color="steelblue")
plt.title("Feature importance used for feature selection")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "09_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Selected {len(selected_indices)} of {len(encoded_feature_names)} encoded features.")
''')

md('''## 17. Train five traditional regression models

The five required baseline/ML regressors are Linear Regression, Decision Tree, Random Forest, Extra Trees, and HistGradientBoosting. They learn the log of INR price and their predictions are transformed back into INR before calculating metrics.

Metrics:

- **MAE**: average absolute prediction error, in INR.
- **MSE**: average squared prediction error, in INR².
- **RMSE**: square root of MSE, in INR; lower is better.
- **R²**: fraction of target variation explained; closer to 1 is better.
''')
code(r'''
regressors = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=18, min_samples_leaf=4, random_state=SEED),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_features=0.9, min_samples_leaf=2,
        n_jobs=2, random_state=SEED
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100, max_features=0.9, min_samples_leaf=2,
        n_jobs=2, random_state=SEED
    ),
    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=180, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=SEED
    ),
}


def regression_metrics(y_true, predicted):
    predicted = np.maximum(0, np.asarray(predicted).reshape(-1))
    mse = mean_squared_error(y_true, predicted)
    return {
        "MAE_INR": mean_absolute_error(y_true, predicted),
        "MSE_INR_squared": mse,
        "RMSE_INR": float(np.sqrt(mse)),
        "R2": r2_score(y_true, predicted),
    }

trained_regressors = {}
ml_result_rows = []
for model_name, estimator in regressors.items():
    start = time.time()
    estimator.fit(X_train_selected, y_train_log)
    pred_inr = np.expm1(estimator.predict(X_test_selected))
    metrics = regression_metrics(y_test, pred_inr)
    metrics.update({"Model": model_name, "Model_Type": "scikit-learn", "Training_Seconds": time.time() - start})
    ml_result_rows.append(metrics)
    trained_regressors[model_name] = estimator
    print(f"{model_name:24s} | RMSE ₹{metrics['RMSE_INR']:,.0f} | R² {metrics['R2']:.4f}")

ml_results_df = pd.DataFrame(ml_result_rows).sort_values("RMSE_INR").reset_index(drop=True)
display(ml_results_df[["Model", "MAE_INR", "MSE_INR_squared", "RMSE_INR", "R2", "Training_Seconds"]].round(3))
''')

md('''## 18. Compare the five traditional models''')
code(r'''
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
plot_ml = ml_results_df.sort_values("RMSE_INR", ascending=True)
sns.barplot(data=plot_ml, x="RMSE_INR", y="Model", color="steelblue", ax=axes[0])
axes[0].set_title("Test RMSE by model (lower is better)")
axes[0].set_xlabel("RMSE (INR)")
sns.barplot(data=plot_ml, x="R2", y="Model", color="steelblue", ax=axes[1])
axes[1].set_title("Test R² by model (higher is better)")
axes[1].set_xlabel("R²")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "10_ml_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 19. Train an ANN regression model with TensorFlow/Keras

The ANN uses the same training-only preprocessor and feature selection. It predicts log(INR price); predictions are converted back to INR for evaluation. Early stopping helps avoid unnecessary epochs and restores the best validation weights.''')
code(r'''
ann = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_selected.shape[1],)),
    tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-5)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.15),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.10),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="linear"),
])
ann.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse",
    metrics=["mae"],
)
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
]
ann_history = ann.fit(
    X_train_selected, y_train_log,
    validation_split=0.15,
    epochs=60,
    batch_size=512,
    callbacks=callbacks,
    verbose=1,
)

ann_pred_inr = np.expm1(ann.predict(X_test_selected, verbose=0).reshape(-1))
ann_metrics = regression_metrics(y_test, ann_pred_inr)
ann_metrics.update({"Model": "ANN (TensorFlow/Keras)", "Model_Type": "ANN", "Training_Seconds": np.nan})
print("ANN test metrics:")
for metric in ["MAE_INR", "MSE_INR_squared", "RMSE_INR", "R2"]:
    val = ann_metrics[metric]
    print(f"{metric}: {val:,.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(ann_history.history["loss"], label="Training loss")
ax.plot(ann_history.history["val_loss"], label="Validation loss")
ax.set_title("ANN training and validation loss (log-INR target)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Mean squared error")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "11_ann_learning_curve.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 20. Final regression comparison and model saving

We compare all five scikit-learn models with the ANN using the same held-out test set and metrics. The best scikit-learn model is always saved as `best_price_model.pkl` (the assignment specifically requests a `.pkl` file). The best overall model is separately recorded so the Streamlit app can use the ANN when it has the lowest test RMSE.''')
code(r'''
all_results_df = pd.concat([ml_results_df, pd.DataFrame([ann_metrics])], ignore_index=True)
all_results_df = all_results_df.sort_values("RMSE_INR", ascending=True).reset_index(drop=True)
all_results_df.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)
display(all_results_df[["Model", "MAE_INR", "MSE_INR_squared", "RMSE_INR", "R2", "Model_Type"]].round(3))

best_sklearn_name = ml_results_df.iloc[0]["Model"]
best_sklearn_estimator = trained_regressors[best_sklearn_name]
price_model_bundle = {
    "model_name": best_sklearn_name,
    "model_type": "scikit-learn",
    "estimator": best_sklearn_estimator,
    "preprocessor": price_preprocessor,
    "selected_indices": selected_indices,
    "model_features": MODEL_FEATURES,
    "selected_feature_names": selected_feature_names,
    "target_transform": "log1p",
    "usd_to_inr": USD_TO_INR,
    "random_state": SEED,
}
joblib.dump(price_model_bundle, ARTIFACT_DIR / "best_price_model.pkl")
joblib.dump({
    "preprocessor": price_preprocessor,
    "selected_indices": selected_indices,
    "model_features": MODEL_FEATURES,
    "selected_feature_names": selected_feature_names,
}, ARTIFACT_DIR / "ann_preprocessing_bundle.pkl")
ann.save(ARTIFACT_DIR / "ann_model.keras")

best_overall_row = all_results_df.iloc[0]
best_model_overall = {
    "model_name": str(best_overall_row["Model"]),
    "model_type": str(best_overall_row["Model_Type"]),
    "rmse_inr": float(best_overall_row["RMSE_INR"]),
    "mae_inr": float(best_overall_row["MAE_INR"]),
    "r2": float(best_overall_row["R2"]),
    "usd_to_inr": USD_TO_INR,
    "test_size": 0.20,
    "random_state": SEED,
}
with open(ARTIFACT_DIR / "best_model_overall.json", "w", encoding="utf-8") as f:
    json.dump(best_model_overall, f, indent=2)
with open(ARTIFACT_DIR / "project_config.json", "w", encoding="utf-8") as f:
    json.dump({"usd_to_inr": USD_TO_INR, "currency_rate_date": "2026-12-26", "price_currency": "INR", "dataset": "diamonds.csv"}, f, indent=2)

print(f"Best sklearn model saved: {best_sklearn_name}")
print("Best overall model:", best_model_overall)
print("Model artifact folder:", ARTIFACT_DIR.resolve())
''')

md('''## 21. Residual / prediction check on the held-out test set

This chart checks whether predictions track the actual held-out prices. Errors will be larger in absolute INR for higher-priced stones; this is one reason the model was trained on a log-transformed target.''')
code(r'''
if best_model_overall["model_type"] == "ANN":
    best_test_pred = ann_pred_inr
else:
    best_test_pred = np.expm1(trained_regressors[best_overall_row["Model"]].predict(X_test_selected))
best_test_pred = np.maximum(0, np.asarray(best_test_pred).reshape(-1))
residual_sample_n = min(5000, len(y_test))
residual_idx = np.random.default_rng(SEED).choice(len(y_test), size=residual_sample_n, replace=False)
actual_sample = y_test.to_numpy()[residual_idx]
pred_sample = best_test_pred[residual_idx]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(actual_sample, pred_sample, alpha=0.25, s=14)
max_val = float(max(np.max(actual_sample), np.max(pred_sample)))
axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=2)
axes[0].set_xlabel("Actual price (INR)")
axes[0].set_ylabel("Predicted price (INR)")
axes[0].set_title(f"Actual vs predicted: {best_overall_row['Model']}")
axes[1].scatter(pred_sample, actual_sample - pred_sample, alpha=0.25, s=14)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_xlabel("Predicted price (INR)")
axes[1].set_ylabel("Residual (actual - predicted)")
axes[1].set_title("Residual plot")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "12_best_model_diagnostics.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 22. Clustering: explicitly exclude price and find the number of segments

For segmentation we use only diamond characteristics: carat, cut, color, clarity, dimensions, dimension ratio, volume, and carat category. **Neither `price` nor `price_inr` nor `price_per_carat` enters the clustering model.** Prices are used later only to describe the discovered segments, as the assignment requests.

K-Means is fitted for k = 2…8. We compare inertia (elbow method) and silhouette score. Silhouette uses a fixed random sample of up to 4,000 diamonds to keep runtime reasonable while the K-Means fit uses the full cleaned dataset.''')
code(r'''
CLUSTER_NUMERIC_FEATURES = ["carat", "depth", "table", "x", "y", "z", "volume", "dimension_ratio",
                           "carat_log1p", "x_log1p", "y_log1p", "z_log1p"]
CLUSTER_CATEGORICAL_FEATURES = ["cut", "color", "clarity", "carat_category"]
CLUSTER_FEATURES = CLUSTER_NUMERIC_FEATURES + CLUSTER_CATEGORICAL_FEATURES

cluster_raw_df = add_engineered_features(clean_df)
X_cluster_raw = cluster_raw_df[CLUSTER_FEATURES].copy()
assert not any(col in X_cluster_raw.columns for col in ["price", "price_inr", "price_per_carat"])
cluster_preprocessor = make_preprocessor(CLUSTER_NUMERIC_FEATURES, CLUSTER_CATEGORICAL_FEATURES)
X_cluster = cluster_preprocessor.fit_transform(X_cluster_raw)
X_cluster = np.asarray(X_cluster, dtype=np.float32)

silhouette_sample_size = min(4000, len(X_cluster))
cluster_scores = []
kmeans_candidates = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=5, max_iter=200, random_state=SEED)
    labels_k = km.fit_predict(X_cluster)
    sil = silhouette_score(X_cluster, labels_k, sample_size=silhouette_sample_size, random_state=SEED)
    cluster_scores.append({"k": k, "inertia": float(km.inertia_), "silhouette_score": float(sil)})
    kmeans_candidates[k] = km
    print(f"k={k}: inertia={km.inertia_:,.0f}, sampled silhouette={sil:.4f}")

cluster_scores_df = pd.DataFrame(cluster_scores)
display(cluster_scores_df.round(4))
cluster_scores_df.to_csv(ARTIFACT_DIR / "cluster_k_evaluation.csv", index=False)
optimal_k = int(cluster_scores_df.loc[cluster_scores_df["silhouette_score"].idxmax(), "k"])
best_kmeans = kmeans_candidates[optimal_k]
cluster_labels = best_kmeans.labels_
print(f"Selected k={optimal_k} by the highest sampled silhouette score.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.lineplot(data=cluster_scores_df, x="k", y="inertia", marker="o", ax=axes[0])
axes[0].set_title("Elbow method: K-Means inertia")
sns.lineplot(data=cluster_scores_df, x="k", y="silhouette_score", marker="o", ax=axes[1])
axes[1].set_title("Silhouette score by k (sampled)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "13_cluster_k_selection.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 23. Profile and name the discovered market segments

The assignment asks us to look at average price, carat, and cut distribution after clustering. This analysis uses `price_inr` only **after** clusters have been created; price is not used to fit K-Means.''')
code(r'''
cluster_profile_data = clean_df.copy()
cluster_profile_data["cluster_id"] = cluster_labels
profiles = cluster_profile_data.groupby("cluster_id").agg(
    diamond_count=("carat", "size"),
    mean_price_inr=("price_inr", "mean"),
    median_price_inr=("price_inr", "median"),
    mean_carat=("carat", "mean"),
    median_carat=("carat", "median"),
    mean_depth=("depth", "mean"),
    mean_table=("table", "mean"),
    most_common_cut=("cut", lambda s: s.mode().iloc[0]),
    most_common_color=("color", lambda s: s.mode().iloc[0]),
    most_common_clarity=("clarity", lambda s: s.mode().iloc[0]),
).reset_index()

# Name clusters by joint rank of mean price and median carat; ID itself is not a quality rank.
profiles["price_rank"] = profiles["mean_price_inr"].rank(method="average", pct=True)
profiles["carat_rank"] = profiles["median_carat"].rank(method="average", pct=True)
profiles["segment_score"] = profiles["price_rank"] + profiles["carat_rank"]
profiles_sorted = profiles.sort_values("segment_score").reset_index(drop=True)
cluster_names = {}
for rank, row in profiles_sorted.iterrows():
    cid = int(row["cluster_id"])
    if len(profiles_sorted) == 2:
        name = "Affordable / Smaller Diamonds" if rank == 0 else "Higher-Value Premium Diamonds"
    elif rank == 0:
        name = "Affordable Small Diamonds"
    elif rank == len(profiles_sorted) - 1:
        name = "Premium Heavy Diamonds"
    else:
        name = f"Mid-range Balanced Diamonds (Segment {rank})"
    cluster_names[str(cid)] = name

profiles["cluster_name"] = profiles["cluster_id"].map(lambda value: cluster_names[str(int(value))])
profiles = profiles.sort_values("cluster_id").reset_index(drop=True)
display(profiles[["cluster_id", "cluster_name", "diamond_count", "mean_price_inr", "median_price_inr", "mean_carat", "median_carat", "most_common_cut", "most_common_color", "most_common_clarity"]].round(2))
profiles.to_csv(ARTIFACT_DIR / "cluster_profiles.csv", index=False)
with open(ARTIFACT_DIR / "cluster_names.json", "w", encoding="utf-8") as f:
    json.dump(cluster_names, f, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.barplot(data=profiles, x="cluster_name", y="mean_price_inr", color="steelblue", ax=axes[0])
axes[0].set_title("Mean price by market segment")
axes[0].set_ylabel("Mean price (INR)")
axes[0].tick_params(axis="x", rotation=35)
sns.barplot(data=profiles, x="cluster_name", y="median_carat", color="steelblue", ax=axes[1])
axes[1].set_title("Median carat by market segment")
axes[1].set_ylabel("Median carat")
axes[1].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "14_cluster_profiles.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md('''## 24. PCA: visualize the clusters in two dimensions

PCA reduces the encoded, scaled clustering feature matrix to two principal components for visualization. PCA is not used as a replacement for the K-Means input in this project; it is a visual interpretation tool.''')
code(r'''
pca_model = PCA(n_components=2, random_state=SEED)
pca_coordinates = pca_model.fit_transform(X_cluster)
cluster_name_by_id = {int(k): v for k, v in cluster_names.items()}
pca_df = pd.DataFrame({
    "PC1": pca_coordinates[:, 0],
    "PC2": pca_coordinates[:, 1],
    "cluster_id": cluster_labels.astype(int),
})
pca_df["cluster_name"] = pca_df["cluster_id"].map(cluster_name_by_id)
pca_sample = pca_df.sample(n=min(10000, len(pca_df)), random_state=SEED).reset_index(drop=True)
pca_sample.to_csv(ARTIFACT_DIR / "cluster_pca_sample.csv", index=False)

plt.figure(figsize=(10, 7))
sns.scatterplot(data=pca_sample, x="PC1", y="PC2", hue="cluster_name", alpha=0.6, s=22, palette="tab10")
plt.title("Diamond market segments: PCA 2D visualization")
plt.legend(title="Market segment", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "15_cluster_pca.png", dpi=150, bbox_inches="tight")
plt.show()
print("Explained variance ratio:", pca_model.explained_variance_ratio_.round(4))
print("Total variance explained by the first two PCs:", round(float(pca_model.explained_variance_ratio_.sum()), 4))
''')

md('''## 25. Save the clustering bundle and model summary

The cluster bundle contains the fitted preprocessor and K-Means model. Streamlit uses the same preprocessor at prediction time; it must not independently re-encode user inputs.''')
code(r'''
cluster_model_bundle = {
    "preprocessor": cluster_preprocessor,
    "kmeans": best_kmeans,
    "cluster_features": CLUSTER_FEATURES,
    "numeric_features": CLUSTER_NUMERIC_FEATURES,
    "categorical_features": CLUSTER_CATEGORICAL_FEATURES,
    "cluster_names": cluster_names,
    "selected_k": optimal_k,
    "pca_model": pca_model,
    "usd_to_inr": USD_TO_INR,
    "random_state": SEED,
}
joblib.dump(cluster_model_bundle, ARTIFACT_DIR / "cluster_model_bundle.pkl")

metrics_summary = {
    "dataset_rows_after_cleaning": int(len(clean_df)),
    "dataset_columns_source": 10,
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "usd_to_inr": USD_TO_INR,
    "best_sklearn_model": str(best_sklearn_name),
    "best_overall_model": str(best_overall_row["Model"]),
    "best_overall_model_type": str(best_overall_row["Model_Type"]),
    "best_overall_rmse_inr": float(best_overall_row["RMSE_INR"]),
    "best_overall_mae_inr": float(best_overall_row["MAE_INR"]),
    "best_overall_r2": float(best_overall_row["R2"]),
    "optimal_cluster_k": int(optimal_k),
    "best_sampled_silhouette": float(cluster_scores_df.loc[cluster_scores_df["k"] == optimal_k, "silhouette_score"].iloc[0]),
}
with open(ARTIFACT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2)
print(json.dumps(metrics_summary, indent=2))
''')

md('''## 26. Smoke-test both prediction workflows

These checks catch common deployment errors before you upload your project. The first test predicts price for a representative diamond; the second predicts its market segment. A smoke test checks that the artifacts work—it is not a new model evaluation.''')
code(r'''
sample_input = pd.DataFrame([{
    "carat": 0.70, "cut": "Ideal", "color": "G", "clarity": "VS1",
    "depth": 61.5, "table": 57.0, "x": 5.70, "y": 5.72, "z": 3.51,
}])
sample_featured = add_engineered_features(sample_input)

price_matrix = price_model_bundle["preprocessor"].transform(sample_featured[price_model_bundle["model_features"]])
price_matrix = np.asarray(price_matrix[:, price_model_bundle["selected_indices"]], dtype=np.float32)
smoke_sklearn_prediction_inr = float(max(0, np.expm1(price_model_bundle["estimator"].predict(price_matrix)[0])))

cluster_matrix = cluster_model_bundle["preprocessor"].transform(sample_featured[cluster_model_bundle["cluster_features"]])
cluster_id = int(cluster_model_bundle["kmeans"].predict(cluster_matrix)[0])
cluster_name = cluster_names[str(cluster_id)]
print(f"Sample estimated price using best scikit-learn model ({best_sklearn_name}): ₹{smoke_sklearn_prediction_inr:,.0f}")
print(f"Sample segment: Cluster {cluster_id} — {cluster_name}")
''')

md('''## 27. Package the artifacts for download from Colab

After all cells complete successfully, this cell bundles the models and evaluation outputs into `submission_artifacts.zip`. In Google Colab it also starts a download of that ZIP. Download it and keep the `artifacts/` folder inside your GitHub project folder.''')
code(r'''
import shutil
artifact_zip = PROJECT_DIR / "submission_artifacts.zip"
if artifact_zip.exists():
    artifact_zip.unlink()
shutil.make_archive(str(artifact_zip.with_suffix("")), "zip", root_dir=ARTIFACT_DIR.parent, base_dir="artifacts")
print("Created:", artifact_zip.resolve())
try:
    from google.colab import files
    files.download(str(artifact_zip))
except Exception:
    print("Not running in Google Colab; download the ZIP from the file browser.")
''')

md('''## 28. Run the Streamlit app and final submission checklist

1. Download the entire project folder from GitHub or your local computer.
2. Ensure the generated `artifacts/` directory contains the files below.
3. Install dependencies with `pip install -r requirements.txt`.
4. Run `streamlit run app.py` in a terminal. The app uses the best overall model chosen in `best_model_overall.json` and displays price predictions in INR and cluster names.
5. Commit the notebook, application, dataset, requirements, README, and generated artifacts to the same GitHub repository.

Expected generated files include `best_price_model.pkl`, `ann_model.keras`, `ann_preprocessing_bundle.pkl`, `cluster_model_bundle.pkl`, `cluster_names.json`, `cluster_profiles.csv`, `cluster_pca_sample.csv`, `model_comparison.csv`, `cluster_k_evaluation.csv`, `metrics_summary.json`, `feature_importance.csv`, and EDA figures.

### Final interpretation template

Use the actual numbers displayed by your executed notebook (do not copy a guessed metric into your report):

- The selected regression model is the model with the lowest held-out test RMSE. Report its MAE, MSE, RMSE, and R² from `artifacts/model_comparison.csv`.
- The ANN is evaluated using exactly the same held-out test set and price scale (INR) as the five traditional regressors.
- The selected K-Means value of `k` is chosen by the highest sampled silhouette score and inspected alongside the elbow plot.
- Segment names are descriptive summaries of cluster price/carat profiles, not ground-truth labels. Cluster IDs have no inherent ranking.
- The clustering model excludes price. The average price in the profile table is only used after fitting K-Means to help explain segments.

**Before submission:** restart and run all notebook cells in order, review warnings/errors, make sure metric tables and plots are visible, then commit the executed notebook and generated artifacts. Do not claim a model result unless the notebook actually produced it.''')

nb.cells = cells
nb.metadata = {
    "colab": {"name": "Diamond_Dynamics_Colab.ipynb", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
}
nbf.write(nb, ROOT / "Diamond_Dynamics_Colab.ipynb")
print(f"Wrote notebook with {len(cells)} cells: {ROOT / 'Diamond_Dynamics_Colab.ipynb'}")
