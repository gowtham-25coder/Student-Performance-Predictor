"""
Student Performance Predictor - Interactive Streamlit Web Application
Author: AI & ML Student
Description: Beginner-friendly machine learning web application built with Streamlit
             to predict student final exam scores based on academic and lifestyle inputs.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ==========================================
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# ==========================================
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI design
st.markdown("""
    <style>
    /* Main Background & Font Styling */
    .main {
        background-color: #f8f9fa;
    }
    
    /* Header Container Styling */
    .header-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    .header-container h1 {
        color: white !important;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .header-container p {
        font-size: 1.1rem;
        opacity: 0.9;
        margin: 0;
    }
    
    /* Card Container Styling */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-left: 5px solid #2a5298;
        margin-bottom: 1rem;
    }
    
    /* Prediction Score Result Box */
    .result-box {
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
    }
    
    /* Category Badges */
    .category-badge {
        font-size: 1.4rem;
        font-weight: bold;
        padding: 0.5rem 1.2rem;
        border-radius: 20px;
        color: white;
        display: inline-block;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)


# ==========================================
# 2. CONFIGURABLE PERFORMANCE CATEGORIES
# ==========================================
PERFORMANCE_CATEGORIES = [
    {"min": 90.0, "max": 100.0, "name": "Excellent", "emoji": "🏆", "color": "#27ae60", "desc": "Outstanding academic performance!"},
    {"min": 75.0, "max": 89.99, "name": "Good", "emoji": "🌟", "color": "#2980b9", "desc": "Solid performance with great potential."},
    {"min": 60.0, "max": 74.99, "name": "Average", "emoji": "📈", "color": "#f39c12", "desc": "Satisfactory performance. Moderate improvement possible."},
    {"min": 0.0,  "max": 59.99, "name": "Needs Improvement", "emoji": "⚠️", "color": "#e74c3c", "desc": "Requires focused attention and additional study support."}
]

def get_performance_category(score):
    """Categorizes final predicted score based on predefined thresholds."""
    clamped_score = float(np.clip(score, 0.0, 100.0))
    for cat in PERFORMANCE_CATEGORIES:
        if cat["min"] <= clamped_score <= cat["max"]:
            return cat
    return PERFORMANCE_CATEGORIES[-1]  # Default fallback


# ==========================================
# 3. RESOURCE CACHING & MODEL LOADING
# ==========================================
@st.cache_resource
def load_ml_model(model_path="models/best_model.pkl"):
    """Loads saved machine learning model package once without retraining."""
    if not os.path.exists(model_path):
        st.error(f"Model file '{model_path}' not found! Please run 'model.py' first.")
        return None
    try:
        artifact = joblib.load(model_path)
        return artifact
    except Exception as e:
        st.error(f"Error loading model artifact: {e}")
        return None


# ==========================================
# 4. MAIN APP INTERFACE
# ==========================================
def main():
    # Header Banner
    st.markdown("""
        <div class="header-container">
            <h1>🎓 Student Performance Predictor</h1>
            <p>Predict student final exam scores using machine learning trained on academic & lifestyle habits</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Load Model Artifact
    artifact = load_ml_model()
    if artifact is None:
        st.stop()
        
    model = artifact['model']
    model_name = artifact['model_name']
    feature_names = artifact['feature_names']
    best_metrics = artifact['best_metrics']
    all_metrics = artifact.get('all_metrics', {})
    imputer_medians = artifact.get('imputer_medians', {})
    
    # Sidebar - Input Form
    st.sidebar.header("📋 Student Data Input")
    st.sidebar.markdown("Provide academic and lifestyle metrics below:")
    
    with st.sidebar.form("student_input_form"):
        study_hours = st.slider(
            "⏱️ Daily Study Hours",
            min_value=0.0, max_value=12.0, value=5.5, step=0.5,
            help="Average hours spent studying per day"
        )
        
        attendance = st.slider(
            "📅 Attendance Percentage (%)",
            min_value=40.0, max_value=100.0, value=85.0, step=1.0,
            help="Overall class attendance percentage"
        )
        
        previous_score = st.number_input(
            "📝 Previous Exam Score (0 - 100)",
            min_value=0.0, max_value=100.0, value=75.0, step=1.0,
            help="Score achieved in the previous examination"
        )
        
        assignment_score = st.number_input(
            "📚 Assignment Score (0 - 100)",
            min_value=0.0, max_value=100.0, value=80.0, step=1.0,
            help="Average score across coursework assignments"
        )
        
        internal_assessment = st.number_input(
            "📊 Internal Assessment Score (0 - 100)",
            min_value=0.0, max_value=100.0, value=78.0, step=1.0,
            help="Score in mid-term/internal quizzes"
        )
        
        sleep_hours = st.slider(
            "😴 Nightly Sleep Hours",
            min_value=3.0, max_value=12.0, value=7.0, step=0.5,
            help="Average hours of sleep per night"
        )
        
        extracurricular = st.radio(
            "⚽ Extracurricular Activities",
            options=["Yes", "No"],
            index=0,
            horizontal=True,
            help="Participates in sports, clubs, or non-academic activities"
        )
        
        predict_submitted = st.form_submit_button("🔮 Predict Performance", use_container_width=True)

    # Main Panel Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Score Prediction", 
        "📊 Data Visualizations", 
        "📈 Model Evaluation", 
        "ℹ️ About Project"
    ])
    
    # ---------------------------------------------------------
    # TAB 1: PREDICTION DASHBOARD
    # ---------------------------------------------------------
    with tab1:
        st.subheader("Student Score Prediction Engine")
        
        # Validation checks
        input_errors = []
        if not (0.0 <= previous_score <= 100.0):
            input_errors.append("Previous score must be between 0 and 100.")
        if not (0.0 <= assignment_score <= 100.0):
            input_errors.append("Assignment score must be between 0 and 100.")
        if not (0.0 <= internal_assessment <= 100.0):
            input_errors.append("Internal assessment score must be between 0 and 100.")
            
        if input_errors:
            for err in input_errors:
                st.error(f"Input Validation Error: {err}")
        else:
            # Prepare Input DataFrame
            extracurricular_binary = 1 if extracurricular == "Yes" else 0
            
            input_data = pd.DataFrame([{
                'Study_Hours': float(study_hours),
                'Attendance': float(attendance),
                'Previous_Score': float(previous_score),
                'Assignment_Score': float(assignment_score),
                'Internal_Assessment': float(internal_assessment),
                'Sleep_Hours': float(sleep_hours),
                'Extracurricular': extracurricular_binary
            }])
            
            # Predict Score
            raw_pred = model.predict(input_data[feature_names])[0]
            predicted_score = float(np.clip(raw_pred, 0.0, 100.0))
            category_info = get_performance_category(predicted_score)
            
            # Display Prediction Result Card
            st.markdown(f"""
                <div class="result-box" style="background-color: {category_info['color']}15; border: 2px solid {category_info['color']};">
                    <h3 style="margin:0; color:#333;">Predicted Final Exam Score</h3>
                    <h1 style="font-size: 3.5rem; margin: 0.5rem 0; color: {category_info['color']};">{predicted_score:.1f} / 100</h1>
                    <div class="category-badge" style="background-color: {category_info['color']};">
                        {category_info['emoji']} {category_info['name']}
                    </div>
                    <p style="margin-top: 0.8rem; color: #555; font-size: 1.05rem;">{category_info['desc']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Key Details Columns
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric(label="Selected Model", value=model_name)
            with col_b:
                st.metric(label="Model R² Score", value=f"{best_metrics['R2']:.4f}")
            with col_c:
                st.metric(label="Model Mean Absolute Error (MAE)", value=f"{best_metrics['MAE']:.2f} pts")
                
            st.divider()
            
            # Input Feature Summary Table
            st.write("#### 📄 Submitted Student Profile")
            summary_df = pd.DataFrame({
                "Feature Metric": [
                    "Study Hours per Day", "Attendance Percentage", "Previous Exam Score",
                    "Assignment Score", "Internal Assessment", "Sleep Hours per Night", "Extracurriculars"
                ],
                "Submitted Value": [
                    f"{study_hours} hrs", f"{attendance:.1f}%", f"{previous_score:.1f} / 100",
                    f"{assignment_score:.1f} / 100", f"{internal_assessment:.1f} / 100", f"{sleep_hours} hrs", extracurricular
                ]
            })
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # ---------------------------------------------------------
    # TAB 2: EXPLORATORY DATA VISUALIZATIONS
    # ---------------------------------------------------------
    with tab2:
        st.subheader("Exploratory Data Analysis (EDA) Charts")
        st.markdown("Visual insights generated from the student dataset analysis:")
        
        analysis_dir = "screenshots/analysis"
        if os.path.exists(analysis_dir):
            chart_files = {
                "Correlation Heatmap": "correlation_heatmap.png",
                "Final Score Distribution": "final_score_distribution.png",
                "Study Hours vs Final Score": "study_hours_vs_final_score.png",
                "Attendance vs Final Score": "attendance_vs_final_score.png",
                "Previous Score vs Final Score": "previous_score_vs_final_score.png"
            }
            
            selected_chart = st.selectbox("Select Chart to View", list(chart_files.keys()))
            chart_path = os.path.join(analysis_dir, chart_files[selected_chart])
            
            if os.path.exists(chart_path):
                img = Image.open(chart_path)
                st.image(img, caption=selected_chart, use_container_width=True)
            else:
                st.info(f"Chart file '{chart_files[selected_chart]}' not found in '{analysis_dir}'.")
        else:
            st.warning("Analysis screenshots directory not found. Run 'data_analysis.py' to generate charts.")

    # ---------------------------------------------------------
    # TAB 3: MODEL EVALUATION & METRICS
    # ---------------------------------------------------------
    with tab3:
        st.subheader("Machine Learning Model Comparison & Evaluation")
        st.markdown("Evaluation metrics computed on unseen test dataset (200 test samples):")
        
        if all_metrics:
            metrics_df = pd.DataFrame(all_metrics).T
            st.table(metrics_df)
            
            st.markdown("""
                > **Metric Explanations**:
                > - **MAE (Mean Absolute Error)**: Average difference between predicted score and actual score (Lower is better).
                > - **RMSE (Root Mean Squared Error)**: Square root of average squared errors, penalizing larger deviations (Lower is better).
                > - **R² Score (Coefficient of Determination)**: Proportion of variance in target explained by features (Closer to 1.0 is better).
            """)
            
            st.success(f"🏆 **Best Model Selected**: **{model_name}** with highest R² score of **{best_metrics['R2']:.4f}**")
        else:
            st.info("No comparative metrics recorded in artifact.")

    # ---------------------------------------------------------
    # TAB 4: ABOUT THE PROJECT
    # ---------------------------------------------------------
    with tab4:
        st.subheader("About the Project")
        st.markdown("""
            ### 📌 Internship Capstone Project: Student Performance Predictor
            
            This machine learning application predicts student final exam performance based on academic engagement 
            and lifestyle features.
            
            #### 🛠️ Machine Learning Workflow:
            1. **Data Ingestion**: Loaded and verified `student_performance.csv` (1,000 records).
            2. **Data Preprocessing**: Imputed missing values using feature medians, encoded binary categorical features, and dropped duplicate entries.
            3. **Exploratory Data Analysis**: Computed correlation heatmaps, feature scatter plots, and score distribution charts.
            4. **Model Training & Comparison**: Evaluated Linear Regression, Decision Tree, and Random Forest models.
            5. **Model Deployment**: Deployed best performing model (**Linear Regression**) via Streamlit web app.
            
            #### 📏 Configurable Performance Thresholds:
            - **90.0 – 100.0**: 🏆 Excellent
            - **75.0 – 89.9**: 🌟 Good
            - **60.0 – 74.9**: 📈 Average
            - **Below 60.0**: ⚠️ Needs Improvement
        """)


if __name__ == "__main__":
    main()
