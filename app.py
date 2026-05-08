import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.templating import Jinja2Templates


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "customer_marketing_model_package.pkl"

app = FastAPI(title="Customer Marketing Intelligence App")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


with open(MODEL_PATH, "rb") as f:
    model_package = pickle.load(f)


kmeans_model = model_package["kmeans_model"]
cluster_scaler = model_package["cluster_scaler"]
cluster_features = model_package["cluster_features"]
cluster_log_features = model_package["cluster_log_features"]

response_model = model_package["response_model"]
response_features = model_package["response_features"]
response_threshold = model_package["response_threshold"]

segment_map = model_package["segment_map"]
recommendation_map = model_package["recommendation_map"]

DEFAULT_VALUES = {
    "age": 44,
    "education": "Graduation",
    "marital_status": "Married",
    "income": 51381.5,
    "kidhome": 0,
    "teenhome": 0,
    "recency": 49,

    "mnt_wines": 173,
    "mnt_fruits": 8,
    "mnt_meat_products": 67,
    "mnt_fish_products": 12,
    "mnt_sweet_products": 8,
    "mnt_gold_prods": 24,

    "num_web_purchases": 4,
    "num_catalog_purchases": 2,
    "num_store_purchases": 5,
    "num_web_visits_month": 6,

    "accepted_cmp1": 0,
    "accepted_cmp2": 0,
    "accepted_cmp3": 0,
    "accepted_cmp4": 0,
    "accepted_cmp5": 0,

    "customer_tenure_days": 356,
}

def parse_number(value: str, default, value_type=float):
    if value is None or value == "":
        return default
    return value_type(value)


def parse_text(value: str, default: str):
    if value is None or value == "":
        return default
    return value


def parse_binary(value: str, default=0):
    if value is None or value == "":
        return default
    return int(value)


def build_input_dataframe(
    age: int,
    education: str,
    marital_status: str,
    income: float,
    kidhome: int,
    teenhome: int,
    recency: int,
    mnt_wines: float,
    mnt_fruits: float,
    mnt_meat_products: float,
    mnt_fish_products: float,
    mnt_sweet_products: float,
    mnt_gold_prods: float,
    num_web_purchases: int,
    num_catalog_purchases: int,
    num_store_purchases: int,
    num_web_visits_month: int,
    accepted_cmp1: int,
    accepted_cmp2: int,
    accepted_cmp3: int,
    accepted_cmp4: int,
    accepted_cmp5: int,
    customer_tenure_days: int,
) -> pd.DataFrame:
    total_spending = (
        mnt_wines
        + mnt_fruits
        + mnt_meat_products
        + mnt_fish_products
        + mnt_sweet_products
        + mnt_gold_prods
    )

    total_purchases = (
        num_web_purchases
        + num_catalog_purchases
        + num_store_purchases
    )

    children = kidhome + teenhome

    previous_campaigns_accepted = (
        accepted_cmp1
        + accepted_cmp2
        + accepted_cmp3
        + accepted_cmp4
        + accepted_cmp5
    )

    input_data = {
        "Age": age,
        "Education": education,
        "Marital_Status": marital_status,
        "Income": income,
        "Kidhome": kidhome,
        "Teenhome": teenhome,
        "Recency": recency,
        "MntWines": mnt_wines,
        "MntFruits": mnt_fruits,
        "MntMeatProducts": mnt_meat_products,
        "MntFishProducts": mnt_fish_products,
        "MntSweetProducts": mnt_sweet_products,
        "MntGoldProds": mnt_gold_prods,
        "NumWebPurchases": num_web_purchases,
        "NumCatalogPurchases": num_catalog_purchases,
        "NumStorePurchases": num_store_purchases,
        "NumWebVisitsMonth": num_web_visits_month,
        "AcceptedCmp1": accepted_cmp1,
        "AcceptedCmp2": accepted_cmp2,
        "AcceptedCmp3": accepted_cmp3,
        "AcceptedCmp4": accepted_cmp4,
        "AcceptedCmp5": accepted_cmp5,
        "Customer_Tenure_Days": customer_tenure_days,
        "Total_Spending": total_spending,
        "Total_Purchases": total_purchases,
        "Children": children,
        "Previous_Campaigns_Accepted": previous_campaigns_accepted,
    }

    return pd.DataFrame([input_data])


def predict_customer(input_df: pd.DataFrame) -> dict:
    response_input = input_df[response_features].copy()

    response_probability = response_model.predict_proba(response_input)[0, 1]
    response_prediction = int(response_probability >= response_threshold)

    cluster_input = input_df[cluster_features].copy()

    for col in cluster_log_features:
        cluster_input[col] = np.log1p(cluster_input[col])

    cluster_scaled = cluster_scaler.transform(cluster_input)
    cluster_id = int(kmeans_model.predict(cluster_scaled)[0])

    segment_name = segment_map[cluster_id]
    recommendation_info = recommendation_map[cluster_id]

    return {
        "cluster_id": cluster_id,
        "segment_name": segment_name,
        "response_probability": round(response_probability * 100, 2),
        "response_prediction": response_prediction,
        "response_threshold": response_threshold,
        "value_level": recommendation_info["value_level"],
        "engagement_level": recommendation_info["engagement_level"],
        "campaign_sensitivity": recommendation_info["campaign_sensitivity"],
        "recommendation": recommendation_info["recommendation"],
    }


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "result": None,
            "error": None,
        },
    )


@app.post("/predict")
def predict(
    request: Request,
    age: str = Form(""),
    education: str = Form(""),
    marital_status: str = Form(""),
    income: str = Form(""),
    kidhome: str = Form(""),
    teenhome: str = Form(""),
    recency: str = Form(""),
    mnt_wines: str = Form(""),
    mnt_fruits: str = Form(""),
    mnt_meat_products: str = Form(""),
    mnt_fish_products: str = Form(""),
    mnt_sweet_products: str = Form(""),
    mnt_gold_prods: str = Form(""),
    num_web_purchases: str = Form(""),
    num_catalog_purchases: str = Form(""),
    num_store_purchases: str = Form(""),
    num_web_visits_month: str = Form(""),
    accepted_cmp1: str = Form(""),
    accepted_cmp2: str = Form(""),
    accepted_cmp3: str = Form(""),
    accepted_cmp4: str = Form(""),
    accepted_cmp5: str = Form(""),
    customer_tenure_days: str = Form(""),
):
    try:
        input_df = build_input_dataframe(
            age=parse_number(age, DEFAULT_VALUES["age"], int),
            education=parse_text(education, DEFAULT_VALUES["education"]),
            marital_status=parse_text(marital_status, DEFAULT_VALUES["marital_status"]),
            income=parse_number(income, DEFAULT_VALUES["income"], float),
            kidhome=parse_number(kidhome, DEFAULT_VALUES["kidhome"], int),
            teenhome=parse_number(teenhome, DEFAULT_VALUES["teenhome"], int),
            recency=parse_number(recency, DEFAULT_VALUES["recency"], int),

            mnt_wines=parse_number(mnt_wines, DEFAULT_VALUES["mnt_wines"], float),
            mnt_fruits=parse_number(mnt_fruits, DEFAULT_VALUES["mnt_fruits"], float),
            mnt_meat_products=parse_number(mnt_meat_products, DEFAULT_VALUES["mnt_meat_products"], float),
            mnt_fish_products=parse_number(mnt_fish_products, DEFAULT_VALUES["mnt_fish_products"], float),
            mnt_sweet_products=parse_number(mnt_sweet_products, DEFAULT_VALUES["mnt_sweet_products"], float),
            mnt_gold_prods=parse_number(mnt_gold_prods, DEFAULT_VALUES["mnt_gold_prods"], float),

            num_web_purchases=parse_number(num_web_purchases, DEFAULT_VALUES["num_web_purchases"], int),
            num_catalog_purchases=parse_number(num_catalog_purchases, DEFAULT_VALUES["num_catalog_purchases"], int),
            num_store_purchases=parse_number(num_store_purchases, DEFAULT_VALUES["num_store_purchases"], int),
            num_web_visits_month=parse_number(num_web_visits_month, DEFAULT_VALUES["num_web_visits_month"], int),

            accepted_cmp1=parse_binary(accepted_cmp1, DEFAULT_VALUES["accepted_cmp1"]),
            accepted_cmp2=parse_binary(accepted_cmp2, DEFAULT_VALUES["accepted_cmp2"]),
            accepted_cmp3=parse_binary(accepted_cmp3, DEFAULT_VALUES["accepted_cmp3"]),
            accepted_cmp4=parse_binary(accepted_cmp4, DEFAULT_VALUES["accepted_cmp4"]),
            accepted_cmp5=parse_binary(accepted_cmp5, DEFAULT_VALUES["accepted_cmp5"]),

            customer_tenure_days=parse_number(
                customer_tenure_days,
                DEFAULT_VALUES["customer_tenure_days"],
                int
            ),
        )

        result = predict_customer(input_df)

        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "result": result,
                "error": None,
            },
        )

    except Exception as e:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "result": None,
                "error": str(e),
            },
        )