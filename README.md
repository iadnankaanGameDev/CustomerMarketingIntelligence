# Customer Marketing Intelligence App

A machine learning portfolio project that combines customer segmentation, campaign response prediction, and business recommendation logic in a FastAPI web application.

## Project Overview

This project uses the Customer Personality Analysis dataset to build a small marketing intelligence application.

The app predicts:

- Customer segment
- Campaign response probability
- Response decision based on a tuned probability threshold
- Customer value level
- Engagement level
- Campaign sensitivity
- Recommended marketing action

This project is built as an educational portfolio project and should not be used directly for real business decisions without further validation.

## Dataset

The project uses a customer marketing campaign dataset containing demographic, spending, purchase channel, and campaign response information.

Main feature groups:

- Demographics: age, education, marital status, income, children at home
- Product spending: wine, fruits, meat, fish, sweets, gold products
- Purchase channels: web, catalog, store purchases, web visits
- Campaign history: previous campaign acceptance
- Target for classification: campaign response

## Main Workflow

The project follows this workflow:

1. Data loading and cleaning
2. Missing value handling
3. Feature engineering
4. Outlier and skewness handling
5. Customer segmentation using KMeans
6. Segment profiling and interpretation
7. Campaign response prediction using machine learning
8. Random Forest hyperparameter tuning
9. Probability threshold optimization
10. FastAPI deployment
11. UI/UX design for a marketing dashboard-style app

## Feature Engineering

Several customer-level features were created:

- `Age`
- `Total_Spending`
- `Total_Purchases`
- `Children`
- `Previous_Campaigns_Accepted`
- `Customer_Tenure_Days`

These features helped convert raw customer information into more meaningful marketing signals.

## Customer Segmentation

KMeans clustering was used to segment customers into three interpretable groups.

Final segments:

1. **High-Spending Non-Responder Customers**
   - High spending
   - Moderate engagement
   - Low campaign sensitivity

2. **Low-Value Low-Engagement Customers**
   - Low income
   - Low spending
   - Low purchase activity

3. **High-Value Campaign-Responsive Customers**
   - High income
   - High spending
   - Strong previous campaign engagement
   - Highest campaign response rate

## Campaign Response Prediction

The `Response` column was used as the target variable.

Since the positive response class was imbalanced, the model was evaluated using more than accuracy:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

Tested models included:

- Logistic Regression baseline
- Logistic Regression with log-transformed skewed features
- Random Forest
- Tuned Random Forest

## Final Model

The final selected response prediction model was:

- **Tuned Random Forest Classifier**
- Probability threshold: **0.45**

Final test results:

| Metric | Score |
|---|---:|
| Accuracy | 0.883 |
| ROC-AUC | 0.902 |
| PR-AUC | 0.665 |
| Response = 1 Precision | 0.59 |
| Response = 1 Recall | 0.72 |
| Response = 1 F1-score | 0.65 |

The threshold was tuned because the goal is not only strict classification, but also identifying likely campaign responders for marketing prioritization.

## Web Application

The FastAPI app allows users to enter customer information and receive:

- Predicted customer segment
- Campaign response probability
- Response prediction
- Customer signals
- Recommended marketing action

The app supports optional inputs:

- Numeric fields can be left blank.
- Dropdown fields include `Unknown / Use default`.
- Empty or unknown inputs are replaced with neutral dataset-based default values.

## Project Structure

```text
CustomerPersonalityAnalysis/
│
├── app.py
├── customer_marketing_model_package.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
└── templates/
    └── index.html

## How to Run Locally

Clone the repository or download the project files.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

On Windows:

```bash
.\.venv\Scripts\activate
```

On macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the FastAPI app:

```bash
uvicorn app:app
```

Then open the app in your browser:

```text
http://127.0.0.1:8000
```

For development, reload mode can also be used:

```bash
uvicorn app:app --reload
```

## Requirements

```txt
fastapi
uvicorn
jinja2
python-multipart
pandas
numpy
scikit-learn==1.6.1
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- KMeans
- Random Forest
- FastAPI
- Jinja2
- HTML
- CSS

## Project Files

```text
CustomerPersonalityAnalysis/
│
├── app.py
├── customer_marketing_model_package.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
└── templates/
    └── index.html
```

## Important Notes

This is an educational machine learning deployment project.

The app uses dataset-driven segmentation and campaign response prediction. The predicted segments, probability scores, and marketing recommendations should be interpreted as portfolio project outputs, not as production-ready business decisions.

Empty or unknown form inputs are replaced with neutral dataset-based default values. This makes the app easier to use while preventing missing inputs from breaking the prediction workflow.

The model package is included in this repository because its file size is small enough for GitHub.

## Future Improvements

Possible future improvements:

- Add screenshots to the README
- Add live deployment with Render, Railway, or a similar platform
- Add probability calibration for the response model
- Add feature importance or SHAP-based explanations
- Add a separate segment analytics dashboard page
- Add Turkish language support
- Add more detailed campaign recommendation rules
- Save default values directly inside the model package
- Compare KMeans with other clustering methods such as Gaussian Mixture Models or Agglomerative Clustering