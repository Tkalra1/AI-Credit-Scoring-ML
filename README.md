# AI-Driven Credit Scoring: A Machine Learning Approach to Predicting Creditworthiness  

📌 Project Overview  
This project explores how Artificial Intelligence (AI) and Machine Learning (ML) can be applied to **predict creditworthiness** of loan applicants using financial, demographic, and behavioral data.  
Traditional credit scoring systems (like FICO) often rely on limited features and rigid statistical models. Our approach leverages modern **ML models** such as Logistic Regression, Random Forests, and Gradient Boosting to build a more **accurate, fair, and adaptive** credit scoring system.  


🚀 Features  
- **Data Preprocessing**: Handling missing values, feature scaling, categorical encoding.  
- **Exploratory Data Analysis (EDA)**: Visualizing feature distributions and correlations.  
- **Feature Engineering**: Creating useful features to improve predictions.  
- **Machine Learning Models**: Logistic Regression, Random Forest, Gradient Boosting.  
- **Model Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC metrics.  
- **Explainability**: Feature importance and SHAP values for model interpretability.  
- **End Goal**: A **high-tech AI-driven credit scoring system** that could replace traditional methods.  


## 🗂️ Project Structure  
├── CreditSystem.ipynb # Jupyter Notebook with full source code
├── requirements.txt # Python dependencies
└── README.md # Project documentation

📊 Dataset

For demonstration, we use a synthetic dataset with the following features:
**Numeric Features**: Age, Income, LoanAmount, CreditScore, DebtRatio, etc.
**Categorical Features**: Gender, MaritalStatus, EmploymentType, EducationLevel.
**Target Variable**: Creditworthy (0 = Default Risk, 1 = Creditworthy)

🤖 Machine Learning Models Used

1.**Logistic Regression** – Baseline interpretability model.
2.**Random Forest Classifier** – Handles non-linearities and complex interactions.
3.**Gradient Boosting (XGBoost/LightGBM)** – High performance and accuracy.

📈 Model Evaluation Metrics

**Accuracy**: Percentage of correct predictions.
**Precision**: Ability to correctly classify good applicants.
**Recall (Sensitivity)**: Ability to identify risky applicants.
**F1 Score**: Balance between precision and recall.
**ROC-AUC**: Measures discrimination power of the model.


🔍 **Gradient Boosting outperformed Logistic Regression and Random Forest.**

Feature importance shows Income, Debt Ratio, and Credit History as top predictors.

**The model achieved**:
 Accuracy: ~85%
 ROC-AUC: ~0.90
 
(Exact results depend on dataset & preprocessing steps)





👨‍💻 Author
    **Taneeshq Kalra**
📍 BTech CSE, Amity University Uttar Pradesh
