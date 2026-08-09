"""
Student Performance Predictor - Exploratory Data Analysis (EDA) Module
Author: AI & ML Student
Description: Loads, inspects, cleans, analyzes the student performance dataset,
             and exports key visualization charts.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive background backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns


def load_dataset(file_path="student_performance.csv"):
    """Loads student performance dataset from CSV file."""
    print("=" * 60)
    print("STEP 1: LOADING DATASET")
    print("=" * 60)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file '{file_path}' not found.")
    
    df = pd.read_csv(file_path)
    print(f"Dataset successfully loaded from '{file_path}'\n")
    return df


def inspect_dataset(df):
    """Displays dataset structure, data types, missing values, duplicates, and stats."""
    print("=" * 60)
    print("STEP 2: DATASET INSPECTION & SUMMARY")
    print("=" * 60)
    
    # 1. Dataset Shape
    print(f"1. Dataset Shape: {df.shape[0]} rows and {df.shape[1]} columns")
    print("-" * 60)
    
    # 2. First 5 Rows
    print("2. First 5 Rows of Dataset:")
    print(df.head())
    print("-" * 60)
    
    # 3. Data Types & Column Info
    print("3. Column Names & Data Types:")
    print(df.dtypes)
    print("-" * 60)
    
    # 4. Missing Values
    print("4. Missing Values per Column:")
    missing_vals = df.isnull().sum()
    print(missing_vals[missing_vals > 0] if missing_vals.sum() > 0 else "No missing values found.")
    print(f"Total missing entries: {missing_vals.sum()}")
    print("-" * 60)
    
    # 5. Duplicate Rows
    duplicates_count = df.duplicated().sum()
    print(f"5. Duplicate Rows Count: {duplicates_count}")
    print("-" * 60)
    
    # 6. Statistical Summary
    print("6. Statistical Summary of Numerical Features:")
    print(df.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].rename(columns={'50%': 'median'}))
    print("=" * 60 + "\n")


def clean_data_copy(df):
    """
    Creates a cleaned copy of the dataset for analysis and visualization:
    - Drops duplicate rows
    - Imputes missing numeric values with median
    - Encodes Extracurricular categorical column (Yes -> 1, No -> 0)
    Does NOT overwrite original CSV file.
    """
    print("=" * 60)
    print("STEP 3: DATA CLEANING (IN-MEMORY COPY)")
    print("=" * 60)
    
    df_clean = df.copy()
    
    # Drop duplicate rows
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    dropped_dupes = initial_rows - len(df_clean)
    print(f"- Dropped {dropped_dupes} duplicate rows.")
    
    # Impute missing numerical values using median
    num_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f"- Imputed missing values in '{col}' with median: {median_val:.2f}")
            
    print(f"Cleaned dataset shape: {df_clean.shape}")
    print("=" * 60 + "\n")
    return df_clean


def generate_visualizations(df_clean, output_dir="screenshots/analysis"):
    """
    Generates and saves key EDA charts:
    1. Study Hours vs Final Score
    2. Attendance vs Final Score
    3. Previous Score vs Final Score
    4. Final Score Distribution
    5. Correlation Heatmap
    """
    print("=" * 60)
    print("STEP 4: GENERATING & SAVING VISUALIZATIONS")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.family': 'sans-serif'})
    
    chart_files = []
    
    # 1. Study Hours vs Final Score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df_clean, x='Study_Hours', y='Final_Score', alpha=0.7, color='#1f77b4', s=60)
    sns.regplot(data=df_clean, x='Study_Hours', y='Final_Score', scatter=False, color='#d62728', line_kws={'linewidth': 2})
    plt.title('Study Hours vs Final Exam Score', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Study Hours per Day', fontsize=12)
    plt.ylabel('Final Exam Score', fontsize=12)
    plt.tight_layout()
    chart1_path = os.path.join(output_dir, 'study_hours_vs_final_score.png')
    plt.savefig(chart1_path, dpi=300)
    plt.close()
    chart_files.append(chart1_path)
    print(f"Saved: {chart1_path}")
    
    # 2. Attendance vs Final Score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df_clean, x='Attendance', y='Final_Score', alpha=0.7, color='#2ca02c', s=60)
    sns.regplot(data=df_clean, x='Attendance', y='Final_Score', scatter=False, color='#ff7f0e', line_kws={'linewidth': 2})
    plt.title('Attendance Percentage vs Final Exam Score', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Attendance Percentage (%)', fontsize=12)
    plt.ylabel('Final Exam Score', fontsize=12)
    plt.tight_layout()
    chart2_path = os.path.join(output_dir, 'attendance_vs_final_score.png')
    plt.savefig(chart2_path, dpi=300)
    plt.close()
    chart_files.append(chart2_path)
    print(f"Saved: {chart2_path}")
    
    # 3. Previous Score vs Final Score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df_clean, x='Previous_Score', y='Final_Score', alpha=0.7, color='#9467bd', s=60)
    sns.regplot(data=df_clean, x='Previous_Score', y='Final_Score', scatter=False, color='#8c564b', line_kws={'linewidth': 2})
    plt.title('Previous Exam Score vs Final Exam Score', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Previous Exam Score', fontsize=12)
    plt.ylabel('Final Exam Score', fontsize=12)
    plt.tight_layout()
    chart3_path = os.path.join(output_dir, 'previous_score_vs_final_score.png')
    plt.savefig(chart3_path, dpi=300)
    plt.close()
    chart_files.append(chart3_path)
    print(f"Saved: {chart3_path}")
    
    # 4. Final Score Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df_clean['Final_Score'], kde=True, color='#17becf', bins=25, edgecolor='black', alpha=0.6)
    plt.title('Distribution of Final Exam Scores', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Final Exam Score', fontsize=12)
    plt.ylabel('Frequency (Student Count)', fontsize=12)
    mean_score = df_clean['Final_Score'].mean()
    median_score = df_clean['Final_Score'].median()
    plt.axvline(mean_score, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_score:.2f}')
    plt.axvline(median_score, color='green', linestyle='-', linewidth=2, label=f'Median: {median_score:.2f}')
    plt.legend(fontsize=11)
    plt.tight_layout()
    chart4_path = os.path.join(output_dir, 'final_score_distribution.png')
    plt.savefig(chart4_path, dpi=300)
    plt.close()
    chart_files.append(chart4_path)
    print(f"Saved: {chart4_path}")
    
    # 5. Correlation Heatmap
    plt.figure(figsize=(9, 7))
    # Select numeric features for correlation
    df_encoded = df_clean.copy()
    if 'Extracurricular' in df_encoded.columns and df_encoded['Extracurricular'].dtype == 'object':
        df_encoded['Extracurricular'] = df_encoded['Extracurricular'].map({'Yes': 1, 'No': 0})
    
    numeric_df = df_encoded.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='Blues', linewidths=0.8, cbar_kws={'label': 'Correlation Coefficient'})
    plt.title('Feature Correlation Matrix Heatmap', fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    chart5_path = os.path.join(output_dir, 'correlation_heatmap.png')
    plt.savefig(chart5_path, dpi=300)
    plt.close()
    chart_files.append(chart5_path)
    print(f"Saved: {chart5_path}")
    
    print("=" * 60)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("=" * 60 + "\n")
    return chart_files


def run_eda_pipeline():
    """Executes full data analysis workflow."""
    df = load_dataset()
    inspect_dataset(df)
    df_clean = clean_data_copy(df)
    charts = generate_visualizations(df_clean)
    print("Exploratory Data Analysis Completed!")


if __name__ == "__main__":
    run_eda_pipeline()
