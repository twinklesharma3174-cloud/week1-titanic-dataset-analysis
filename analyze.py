"""
Week 1: Explore a Dataset
Titanic dataset analysis using pandas, matplotlib, and seaborn.

Dataset: Kaggle Titanic - train.csv
https://www.kaggle.com/competitions/titanic/data

Run:
    pip install -r requirements.txt
    python analyze.py

The script expects train.csv in the project root.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "train.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


def load_data(path: Path) -> pd.DataFrame:
    """Load the Titanic CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(
            "train.csv not found. Download it from Kaggle and place it "
            "in the project root folder."
        )
    return pd.read_csv(path)


def inspect_data(df: pd.DataFrame) -> None:
    """Print dataset dimensions, data types, missing values, and statistics."""
    print("\n" + "=" * 60)
    print("TITANIC DATASET OVERVIEW")
    print("=" * 60)
    print(f"\nDataset shape: {df.shape[0]} rows × {df.shape[1]} columns")

    print("\nColumn data types:")
    print(df.dtypes)

    print("\nMissing values:")
    missing = df.isnull().sum().sort_values(ascending=False)
    print(missing[missing > 0] if (missing > 0).any() else "No missing values")

    print("\nBasic numerical statistics:")
    print(df.describe())

    print("\nSurvival counts:")
    print(df["Survived"].value_counts().rename(index={0: "Did not survive", 1: "Survived"}))


def create_visualizations(df: pd.DataFrame) -> None:
    """Create and save four exploratory data analysis charts."""

    # 1. Survival distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    survival = df["Survived"].value_counts().sort_index()
    survival.index = ["Did not survive", "Survived"]
    bars = ax.bar(survival.index, survival.values)
    ax.set_title("Titanic Passenger Survival Distribution")
    ax.set_xlabel("Survival status")
    ax.set_ylabel("Number of passengers")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{int(bar.get_height())}", ha="center")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "survival_distribution.png", dpi=200)
    plt.close(fig)

    # 2. Passenger distribution by sex
    fig, ax = plt.subplots(figsize=(7, 4))
    sex_counts = df["Sex"].value_counts()
    bars = ax.bar(sex_counts.index, sex_counts.values)
    ax.set_title("Passenger Distribution by Sex")
    ax.set_xlabel("Sex")
    ax.set_ylabel("Number of passengers")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{int(bar.get_height())}", ha="center")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "passengers_by_sex.png", dpi=200)
    plt.close(fig)

    # 3. Missing values by column
    fig, ax = plt.subplots(figsize=(8, 4))
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    ax.bar(missing.index, missing.values)
    ax.set_title("Missing Values by Column")
    ax.set_xlabel("Column")
    ax.set_ylabel("Number of missing entries")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "missing_values.png", dpi=200)
    plt.close(fig)

    # 4. Correlation heatmap
    numeric_df = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm",
                fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap of Numerical Features")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(fig)

    print(f"\nFour charts saved in: {OUTPUT_DIR}")


def main() -> None:
    df = load_data(DATA_PATH)
    inspect_data(df)
    create_visualizations(df)
    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
