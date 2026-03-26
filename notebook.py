import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium", auto_download=["html"])

with app.setup:
    import marimo as mo
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import logging
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logger = logging.getLogger(__name__)

    sns.set_theme(style="whitegrid")

    DATA_DIR = Path("data")
    OUTPUT_DIR = Path("outputs")
    OUTPUT_DIR.mkdir(exist_ok=True)

    mo.md("# Heart Disease Data Analysis")


@app.cell
def load_data():
    mo.md("## 1. Data Loading")

    raw_df = pd.read_csv(DATA_DIR / "heart.csv")
    logger.info(f"Loaded dataset with shape: {raw_df.shape}")

    mo.vstack([
        mo.md(f"**Shape:** {raw_df.shape[0]} rows, {raw_df.shape[1]} columns"),
        mo.md("**Data Types:**"),
        mo.ui.table(
            raw_df.dtypes.reset_index().rename(
                columns={"index": "Column", 0: "Type"}
            ).to_dict("records"),
            label="Column Types",
        ),
        mo.md("**First 10 Rows:**"),
        mo.ui.table(raw_df.head(10).to_dict("records"), label="Preview"),
    ])
    return (raw_df,)


@app.cell
def inspect_data(raw_df):
    mo.md("## 2. Data Inspection")

    missing_counts = raw_df.isnull().sum()
    duplicate_count = raw_df.duplicated().sum()

    range_info = raw_df.describe().T[["min", "max"]].reset_index()
    range_info.columns = ["Column", "Min", "Max"]

    mo.vstack([
        mo.md(f"**Duplicate rows:** {duplicate_count}"),
        mo.md("**Missing values per column:**"),
        mo.ui.table(
            missing_counts.reset_index().rename(
                columns={"index": "Column", 0: "Missing"}
            ).to_dict("records"),
            label="Missing Values",
        ),
        mo.md("**Value ranges:**"),
        mo.ui.table(range_info.to_dict("records"), label="Ranges"),
    ])
    return


@app.cell
def clean_data(raw_df):
    mo.md("## 3. Data Cleaning")

    df = raw_df.drop_duplicates()
    rows_removed = len(raw_df) - len(df)
    logger.info(f"Removed {rows_removed} duplicate rows")

    def is_age_valid(age: int) -> bool:
        return 0 <= age <= 120

    def is_cholesterol_valid(chol: int) -> bool:
        return chol > 0

    invalid_age = ~df["age"].apply(is_age_valid)
    invalid_chol = ~df["chol"].apply(is_cholesterol_valid)

    if invalid_age.any():
        logger.warning(f"Removing {invalid_age.sum()} rows with invalid age")
        df = df[~invalid_age]
    if invalid_chol.any():
        logger.warning(f"Removing {invalid_chol.sum()} rows with invalid cholesterol")
        df = df[~invalid_chol]

    cp_labels = {0: "typical angina", 1: "atypical angina", 2: "non-anginal", 3: "asymptomatic"}
    sex_labels = {0: "female", 1: "male"}
    fbs_labels = {0: "<=120 mg/dl", 1: ">120 mg/dl"}
    restecg_labels = {0: "normal", 1: "ST-T abnormality", 2: "LV hypertrophy"}
    slope_labels = {0: "upsloping", 1: "flat", 2: "downsloping"}
    thal_labels = {0: "normal", 1: "fixed defect", 2: "reversible defect", 3: "reversible defect"}
    target_labels = {0: "no disease", 1: "disease"}

    df = df.copy()
    df["cp_label"] = df["cp"].map(cp_labels)
    df["sex_label"] = df["sex"].map(sex_labels)
    df["fbs_label"] = df["fbs"].map(fbs_labels)
    df["restecg_label"] = df["restecg"].map(restecg_labels)
    df["slope_label"] = df["slope"].map(slope_labels)
    df["thal_label"] = df["thal"].map(thal_labels)
    df["target_label"] = df["target"].map(target_labels)

    df.to_csv(DATA_DIR / "heart_cleaned.csv", index=False)
    logger.info(f"Saved cleaned data: {len(df)} rows")

    mo.vstack([
        mo.md(f"""
    ### Cleaning Summary

    - **Original rows:** {len(raw_df)}
    - **Duplicates removed:** {rows_removed}
    - **Invalid age rows removed:** {invalid_age.sum()}
    - **Invalid cholesterol rows removed:** {invalid_chol.sum()}
    - **Final row count:** {len(df)}
    - Saved to `data/heart_cleaned.csv`
    """),
    ])
    return (df,)


@app.cell
def descriptive_stats(df):
    mo.md("## 4. Descriptive Statistics")

    stats_by_target = df.groupby("target_label").describe().T
    stats_by_target = stats_by_target.reset_index()
    stats_by_target.columns = ["Column", "Stat", "No Disease", "Disease"]

    numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    filtered_stats = stats_by_target[
        stats_by_target["Column"].isin(numeric_cols)
    ].copy()

    for col in ["No Disease", "Disease"]:
        filtered_stats[col] = filtered_stats[col].round(2)

    mo.vstack([
        mo.md("**Key numeric features grouped by heart disease status:**"),
        mo.ui.table(filtered_stats.to_dict("records"), label="Descriptive Statistics"),
    ])
    return


@app.cell
def distribution_plots(df):
    mo.md("## 5. Distribution Plots")

    def plot_distribution(data: pd.DataFrame, column: str, title: str, ax) -> None:
        sns.histplot(
            data=data,
            x=column,
            hue="target_label",
            kde=True,
            ax=ax,
            palette="Set2",
        )
        ax.set_title(title)
        ax.set_xlabel(column)

    _fig, _axes = plt.subplots(1, 3, figsize=(16, 5))

    plot_distribution(df, "age", "Age Distribution by Target", _axes[0])
    plot_distribution(df, "chol", "Cholesterol Distribution by Target", _axes[1])
    plot_distribution(df, "thalach", "Max Heart Rate Distribution by Target", _axes[2])

    _fig.tight_layout()
    _fig.savefig(OUTPUT_DIR / "distribution_plots.png", dpi=150, bbox_inches="tight")

    _fig
    return


@app.cell
def categorical_bar_charts(df):
    mo.md("## 6. Categorical Bar Charts")

    def plot_categorical_bars(
        data: pd.DataFrame, column: str, title: str, ax
    ) -> None:
        counts = data.groupby([column, "target_label"]).size().reset_index(name="count")
        sns.barplot(
            data=counts,
            x=column,
            y="count",
            hue="target_label",
            palette="Set2",
            ax=ax,
        )
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)

    _fig, _axes = plt.subplots(1, 3, figsize=(16, 5))

    plot_categorical_bars(df, "cp_label", "Chest Pain Type by Target", _axes[0])
    plot_categorical_bars(df, "sex_label", "Sex by Target", _axes[1])
    plot_categorical_bars(df, "fbs_label", "Fasting Blood Sugar by Target", _axes[2])

    _fig.tight_layout()
    _fig.savefig(OUTPUT_DIR / "categorical_bar_charts.png", dpi=150, bbox_inches="tight")

    _fig
    return


@app.cell
def relationship_plots(df):
    mo.md("## 7. Relationship Plots")

    _fig, _axes = plt.subplots(1, 3, figsize=(16, 5))

    sns.scatterplot(
        data=df,
        x="age",
        y="thalach",
        hue="target_label",
        palette="Set2",
        alpha=0.7,
        ax=_axes[0],
    )
    _axes[0].set_title("Age vs Max Heart Rate")

    sns.boxplot(
        data=df,
        x="target_label",
        y="chol",
        palette="Set2",
        ax=_axes[1],
    )
    _axes[1].set_title("Cholesterol by Target")

    sns.boxplot(
        data=df,
        x="target_label",
        y="trestbps",
        palette="Set2",
        ax=_axes[2],
    )
    _axes[2].set_title("Resting Blood Pressure by Target")

    _fig.tight_layout()
    _fig.savefig(OUTPUT_DIR / "relationship_plots.png", dpi=150, bbox_inches="tight")

    _fig
    return


@app.cell
def correlation_heatmap(df):
    mo.md("## 8. Correlation Heatmap")

    numeric_columns = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "target"]
    corr_matrix = df[numeric_columns].corr()

    _fig, _ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        ax=_ax,
    )
    _ax.set_title("Correlation Heatmap of Numeric Features")

    _fig.tight_layout()
    _fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150, bbox_inches="tight")

    _fig
    return


@app.cell
def group_analysis(df):
    mo.md("## 9. Group Analysis")

    key_metrics = ["age", "trestbps", "chol", "thalach", "oldpeak"]

    mean_by_target = df.groupby("target_label")[key_metrics].mean().round(2)
    median_by_target = df.groupby("target_label")[key_metrics].median().round(2)

    summary = pd.concat(
        [mean_by_target.T.rename(columns={"no disease": "Mean (No Disease)", "disease": "Mean (Disease)"}),
         median_by_target.T.rename(columns={"no disease": "Median (No Disease)", "disease": "Median (Disease)"})],
        axis=1,
    )
    summary.index.name = "Metric"
    summary = summary.reset_index()

    output_path = OUTPUT_DIR / "group_analysis.csv"
    summary.to_csv(output_path, index=False)
    logger.info(f"Saved group analysis to {output_path}")

    mo.vstack([
        mo.md("**Mean and median of key metrics by heart disease status:**"),
        mo.ui.table(summary.to_dict("records"), label="Group Analysis"),
    ])
    return


@app.cell
def cross_tabulations(df):
    mo.md("## 10. Cross-tabulations")

    def format_crosstab(ct: pd.DataFrame) -> pd.DataFrame:
        pct = ct.div(ct.sum(axis=1), axis=0).multiply(100).round(1)
        combined = ct.astype(str) + " (" + pct.astype(str) + "%)"
        return combined.reset_index()

    cp_ct = pd.crosstab(df["cp_label"], df["target_label"])
    sex_ct = pd.crosstab(df["sex_label"], df["target_label"])

    cp_formatted = format_crosstab(cp_ct)
    sex_formatted = format_crosstab(sex_ct)

    mo.vstack([
        mo.md("### Chest Pain Type vs Target"),
        mo.ui.table(cp_formatted.to_dict("records"), label="CP vs Target"),
        mo.md("### Sex vs Target"),
        mo.ui.table(sex_formatted.to_dict("records"), label="Sex vs Target"),
    ])
    return


@app.cell
def key_findings(df):
    mo.md("## 11. Key Findings")

    disease_count = len(df[df["target"] == 1])
    no_disease_count = len(df[df["target"] == 0])
    disease_pct = round(disease_count / len(df) * 100, 1)

    avg_age_disease = round(df[df["target"] == 1]["age"].mean(), 1)
    avg_age_no_disease = round(df[df["target"] == 0]["age"].mean(), 1)

    avg_thalach_disease = round(df[df["target"] == 1]["thalach"].mean(), 1)
    avg_thalach_no_disease = round(df[df["target"] == 0]["thalach"].mean(), 1)

    avg_chol_disease = round(df[df["target"] == 1]["chol"].mean(), 1)
    avg_chol_no_disease = round(df[df["target"] == 0]["chol"].mean(), 1)

    mo.md(f"""
    ### Summary of Key Insights

    1. **Dataset composition:** After removing duplicates, the dataset contains {len(df)} unique records.
       {disease_pct}% of patients have heart disease ({disease_count} vs {no_disease_count}).

    2. **Age:** Patients with heart disease are slightly younger on average
       ({avg_age_disease} vs {avg_age_no_disease} years), suggesting age alone is not a strong predictor.

    3. **Max heart rate (thalach):** Patients with heart disease have a notably higher max heart rate
       ({avg_thalach_disease} vs {avg_thalach_no_disease} bpm), making it one of the stronger indicators.

    4. **Cholesterol:** Average cholesterol is similar between groups
       ({avg_chol_disease} vs {avg_chol_no_disease} mg/dl), suggesting cholesterol alone has limited
       discriminative power in this dataset.

    5. **Chest pain type:** Asymptomatic chest pain is most strongly associated with absence of disease,
       while atypical angina and non-anginal pain are more common in disease-positive patients.

    6. **Sex:** Males are more represented in the dataset and show a higher rate of heart disease
       compared to females.

    7. **Correlations:** Max heart rate (thalach) shows a positive correlation with disease presence,
       while oldpeak and ca (number of major vessels) show negative correlations.
    """)
    return


if __name__ == "__main__":
    app.run()
