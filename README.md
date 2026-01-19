# User-Engagement-and-Retention-Analysis-for-a-Fitness-Platform
This analysis examines user engagement patterns on a subscription-based fitness platform. Results indicate that **workout completion** is the primary driver of engagement, while commonly used metrics such as **video views** and **user tenure** are unreliable indicators of true engagement.

## 📌 Project Overview
This project analyzes user engagement and retention behavior on a subscription-based fitness platform. The goal is to identify which user behaviors truly drive engagement, differentiate between new and returning users, and provide actionable insights that can reduce churn and improve long-term retention.

The analysis follows the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** framework and is designed to support data-driven decision-making for product, marketing, and executive teams.

---

## 🎯 Business Objectives
- Identify key engagement behaviors that correlate with user retention
- Distinguish behavioral patterns between new and returning users
- Evaluate whether common engagement metrics (e.g., video views) are reliable indicators of true engagement
- Provide recommendations for improving retention and redefining engagement KPIs

---

## 🧠 Key Insights
- **Completed workouts** have a strong positive correlation with overall engagement (≈ 0.70)
- **Video views alone** show almost no correlation with engagement (≈ 0.03)
- Engagement should be measured by **workout completion**, not content starts
- Returning users dominate the platform, indicating a mature user base
- Data quality issues (e.g., age outliers, categorical typos) significantly affect analysis and were corrected

---

## 📊 Dataset Description
The dataset contains **1,000 user records** with the following features:
- User demographics (Age, Gender)
- Subscription details (Subscription Date, User Type)
- Behavioral metrics (Video Views, Completed Workouts)
- Engagement score (derived metric)
- Workout preferences

---

## 🔍 Methodology (CRISP-DM)
### 1. Business Understanding
Defined business goals, stakeholder needs, and analytical questions.

### 2. Data Understanding
- Univariate and bivariate analysis
- Distribution analysis and visualization
- Identification of missing values and outliers

### 3. Data Preparation
- Corrected data entry errors
- Imputed missing values
- Engineered new features (TenureDays, EngagementCategory)
- Filtered key user segments for focused analysis

### 4. Next Steps (Proposed)
- User segmentation using clustering (e.g., K-Means)
- Churn prediction using classification models
- Deployment into dashboards and retention campaigns

---

## 🛠 Tools & Technologies
- **Python**
- pandas, numpy
- matplotlib, seaborn
- Jupyter Notebook

---

```pyhton
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# Part 2: Data Understanding
# ==============================================================================
print("--- Part 2: Data Understanding ---")

# Load the dataset from the CSV file
try:
    df = pd.read_csv('fitness.csv')
    print("Successfully loaded fitness.csv")
except FileNotFoundError:
    print("Error: fitness.csv not found. Please ensure the file is in the correct directory.")
    df = None

# Proceed only if the dataset was loaded successfully
if df is not None:
    # Display the first few rows of the dataset
    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    # Display basic information about the dataset
    print("\nDataset Info:")
    df.info()

    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Display summary statistics for numerical columns
    print("\nSummary Statistics (Numerical Variables):")
    print(df.describe())

    # Display the distribution of categorical variables
    print("\nCategorical Variables Distribution:")
    categorical_cols = ['UserType', 'WorkoutType', 'Gender']
    for col in categorical_cols:
        print(f"\n{col} distribution:")
        print(df[col].value_counts())

    # ==============================================================================
    # Visualize Distributions
    # ==============================================================================
    print("\n--- Visualizing Distributions ---")

    # Set plot style
    sns.set(style="whitegrid")

    # Plot histograms for numerical variables
    numerical_cols = ['VideoViews', 'CompletedWorkouts', 'EngagementScore', 'Age']
    df[numerical_cols].hist(bins=20, figsize=(14, 10), edgecolor='black')
    plt.suptitle("Distributions of Numerical Variables", fontsize=18)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # Plot bar charts for categorical variables
    fig, axes = plt.subplots(1, len(categorical_cols), figsize=(18, 5))
    for i, col in enumerate(categorical_cols):
        sns.countplot(data=df, x=col, ax=axes[i], palette='Set2')
        axes[i].set_title(f'Distribution of {col}', fontsize=14)
        axes[i].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # Correlation Analysis
    # ==============================================================================
    print("\n--- Correlation Analysis ---")

    # Compute correlations between key numerical variables
    corr_matrix = df[numerical_cols].corr()
    print("\nCorrelation Matrix:")
    print(corr_matrix)

    # Visualize correlation matrix with heatmap
    plt.figure(figsize=(10, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Numerical Variables", fontsize=16)
    plt.show()

    # ==============================================================================
    # Part 3: Outlier Detection
    # ==============================================================================
    print("\n--- Outlier Detection ---")

    # Create boxplots for numerical variables to detect outliers
    plt.figure(figsize=(15, 10))
    plt.suptitle("Box Plots of Numerical Variables for Outlier Detection", fontsize=18, y=0.95)

    for i, col in enumerate(numerical_cols):
        plt.subplot(2, 2, i + 1)
        sns.boxplot(y=df[col])
        plt.title(f'Box Plot of {col}', fontsize=14)
        plt.ylabel(col)

    # Adjust layout and display the plots
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig('outlier_boxplots.png')
    plt.show()

    print("\nSaved outlier detection plots to outlier_boxplots.png")

