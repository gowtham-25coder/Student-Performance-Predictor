# Student-Performance-Predictor

# 🎓 Student Performance Predictor

## 📌 Project Overview

Student Performance Predictor is a machine learning project that predicts
a student's final academic score based on different academic and lifestyle
factors.

The project demonstrates the complete basic machine learning workflow,
including data collection, data analysis, visualization, model training,
model evaluation, and prediction.

This project is being developed as part of my AI & ML internship final
project.

---

## 🎯 Objective

The main objective of this project is to understand how machine learning
can be used to analyze student-related data and predict academic performance.

The system takes factors such as study hours, attendance, previous scores,
assignment performance, and other relevant features to predict the student's
final score.

---

## ✨ Current Features

- Student performance dataset
- Dataset exploration using Pandas
- Data cleaning checks
- Missing-value analysis
- Duplicate-value analysis
- Statistical analysis
- Exploratory Data Analysis (EDA)
- Data visualization
- Machine learning model training
- Model comparison
- Student performance prediction
- Interactive web application using Streamlit

> Note: Some features will be added as the project development progresses.

---

## 📊 Dataset

The project uses a student performance dataset containing academic and
lifestyle-related information.

Example features include:

- Study Hours
- Attendance Percentage
- Previous Exam Score
- Assignment Score
- Internal Assessment Score
- Sleep Hours
- Extracurricular Participation

### Target Variable

The target variable is:

**Final Score**

The machine learning model will learn the relationship between the input
features and the final score.

---

## 🔍 Data Analysis

The dataset is analyzed using Python and Pandas.

The analysis includes:

- Dataset shape
- Column information
- Data types
- Missing values
- Duplicate records
- Statistical summary
- Feature relationships

Visualizations include:

- Study Hours vs Final Score
- Attendance vs Final Score
- Previous Score vs Final Score
- Final Score Distribution
- Feature Correlation Heatmap

---

## 🤖 Machine Learning

The project will compare multiple machine learning regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

The models will be evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The best-performing model will be selected for the final prediction
application.

---

## 🌐 Application

The final project will include an interactive Streamlit application.

Users will be able to enter student information and receive a predicted
final score.

Example:

    Study Hours: 6
    Attendance: 88%
    Previous Score: 75
    Assignment Score: 82

    Predicted Final Score: 81.7

The application will also display a performance category such as:

- Excellent
- Good
- Average
- Needs Improvement

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Git
- GitHub

---

## 📁 Project Structure

    Student-Performance-Predictor/
    │
    ├── data_analysis.py
    ├── student_performance.csv
    ├── README.md
    ├── .gitignore
    │
    ├── screenshots/
    │
    ├── model.py
    │
    └── app.py

---

## ⚙️ Installation

Clone the repository:

    git clone https://github.com/gowtham-25coder/Student-Performance-Predictor.git

Move into the project directory:

    cd Student-Performance-Predictor

Create a virtual environment:

    python -m venv venv

Activate the virtual environment on Windows:

    venv\Scripts\activate

Install the required packages:

    pip install -r requirements.txt

---

## ▶️ How to Run

### Data Analysis

Run:

    python data_analysis.py

### Machine Learning Model

Run:

    python model.py

### Streamlit Application

Run:

    streamlit run app.py

---

## 📸 Screenshots

Screenshots of the project will be added here as the application
development progresses.

### Data Analysis

![Data Analysis](screenshots/analysis.png)

### Prediction Interface

![Prediction](screenshots/prediction.png)

### Dashboard

![Dashboard](screenshots/dashboard.png)

---

## 📈 Model Evaluation

Model evaluation results will be added after training and comparing
the machine learning models.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | TBD | TBD | TBD |
| Decision Tree | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD |

The best model will be selected based on the actual evaluation results.

---

## 🤖 AI Tools Used

During the development of this project, I explored AI tools such as:

- ChatGPT
- Gemini
- Google Antigravity

These tools were used for:

- Understanding programming concepts
- Project planning
- Code suggestions
- Debugging
- Research
- Documentation
- Improving development productivity

The generated suggestions were reviewed, tested, and modified during
development. The project was not simply generated and submitted without
verification.

---

## 📚 What I Learned

Through this project, I am learning how to apply machine learning to a
real-world style problem.

I practiced:

- Python programming
- Data analysis using Pandas
- Numerical operations using NumPy
- Data visualization
- Exploratory Data Analysis
- Machine learning
- Model evaluation
- Streamlit application development
- Git and GitHub
- AI-assisted development

---

## 🚀 Future Improvements

Possible future improvements include:

- Adding more student-related features
- Improving model performance
- Testing additional machine learning algorithms
- Adding more interactive visualizations
- Deploying the application online
- Adding prediction history
- Improving the user interface

---

## 👨‍💻 Author

**Gowtham M**

AI & ML Internship Student

GitHub:
https://github.com/gowtham-25coder

---

## 📄 Project Status

🚧 Currently under development as part of my AI & ML internship final
project.
