# Predicting Student Math Success Using Statistical and Machine Learning Models

This project explores how academic, behavioral, and family-related factors influence student performance in mathematics.  
By combining **statistical learning** and **machine learning**, it demonstrates how data-driven modeling can support educational policy and early intervention programs.

---

## 🎯 Project Overview
Using a dataset of 382 students from two merged academic records (Math and Portuguese), this project identifies what drives math success and compares predictive performance across models.  
It bridges interpretability and predictive accuracy through a comparative study of:

- **Linear Regression** (continuous grade prediction)
- **Logistic Regression** (pass/fail classification)
- **Lasso Logistic Regression** (feature selection + regularization)
- **Random Forest** (nonlinear patterns and interactions)
- **Stacked Ensemble** (meta-model combining all three)

---

## 🧩 Key Objectives
- Identify the strongest predictors of math success  
- Evaluate how well regression- vs. classification-based models perform  
- Test whether model stacking improves predictive accuracy and reliability  

---

## 🧠 Insights & Findings
- **Academic history (G1 & G2 Math)** was the most powerful predictor across all models.  
- **Family education and school support programs** showed meaningful positive influence on outcomes.  
- **Random Forest** achieved the highest single-model performance (AUC = 0.983, Accuracy = 94.7%).  
- **Stacked Ensemble** outperformed all base learners (AUC = 0.985) while maintaining interpretability.  
- Behavioral factors such as **absences**, **study time**, and **alcohol use** had consistent directional effects, aligning with prior educational research.

---

## 🧮 Tech Stack
- **Languages & Libraries:** R, caret, glmnet, randomForest, ggplot2  
- **Methods:** Linear/Logistic Regression, Lasso Regularization, Random Forest, Stacked Ensemble  
- **Evaluation Metrics:** Accuracy, AUC, Sensitivity, Specificity, Kappa  

---

## 📊 Methodology
1. **Data Integration** – merged Math and Portuguese datasets on 13 shared identifiers  
2. **EDA** – visualized distributions, correlations, and socioeconomic trends  
3. **Modeling** – built regression and classification models with variable selection  
4. **Cross-Validation** – used 10-fold CV for fair comparison  
5. **Model Stacking** – meta-learner combined model probabilities to maximize AUC  

---

## 🧩 Interpretation & Applications
The results support the use of **machine learning as an early-warning system** for students at risk of failing math.  
The models can help educators and policymakers allocate tutoring, counseling, or academic resources more effectively — turning data into measurable educational impact.

---

## 🚀 Future Work
- Incorporate additional learners (SVMs, Gradient Boosting, Neural Networks)  
- Apply the approach to other academic subjects for generalization  
- Explore cross-institutional data for demographic comparison  

---

*Contributors:*  
**Bader Rezek** – Lead EDA + Logistic Regression + Visualization + Report Design  
**Fatima Mora Garcia** – Lasso Regression + Stacked Ensemble + Integration  
**Zaina Khalil** – Data Preparation + Linear Regression + Reporting  

*University of Illinois Chicago – STAT 385 (Spring 2025)*
