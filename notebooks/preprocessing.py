import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, FunctionTransformer


def add_simple_features(df):
    """cleaning data and 3 features"""
    out = df.copy()

    # cleaning extra spaces in categoral data
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})

    # replacing NULL in Agent and Company with 'Direct'
    for col in ["Agent", "Company"]:
        if col in out.columns:
            out[col] = out[col].replace({"NULL": "Direct"}).fillna("Direct")

    out["Children"] = pd.to_numeric(out["Children"], errors="coerce")

    # 3 feature engineering
    # avalible at time of booking
    out["total_nights"] = out["StaysInWeekendNights"].fillna(0)+ out["StaysInWeekNights"].fillna(0)
    out["total_guests"] = out["Adults"].fillna(0) + out["Children"].fillna(0) + out["Babies"].fillna(0)
    out["weekend_ratio"] = np.where(out["total_nights"] > 0,out["StaysInWeekendNights"] / out["total_nights"],0.0)
    return out


def make_classification_preprocessor(
    feature_set="engineered",
    scaler="standard",
    use_log=True,
    include_deposit= True,
    min_freq= 0.01
):
    """making a preprocessing pipeline for classification"""
    # right-skewed numerical columns so normalizing using "log1p"
    skewed_cols = ["LeadTime", "PreviousCancellations", "PreviousBookingsNotCanceled"]

    base_num = [
        "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
        "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
        "IsRepeatedGuest", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"
    ]
    eng_num = ["total_nights", "total_guests", "weekend_ratio"]

    cat_cols = [
        "hotel", "ArrivalDateMonth", "Meal", "Country",
        "MarketSegment", "DistributionChannel", "ReservedRoomType", "CustomerType"
    ]
    if include_deposit:
        cat_cols.append("DepositType")

    if feature_set == "original":
        other_num = base_num
    elif feature_set == "engineered":
        other_num = base_num + eng_num
    elif feature_set == "reduced":
        other_num = [
            "ArrivalDateYear", "ArrivalDateWeekNumber",
            "Adults", "Children", "IsRepeatedGuest",
            "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
            "total_nights", "weekend_ratio"
        ]
    else:
        raise ValueError("feature_set must be 'original' or 'engineered' or 'reduced'")

    # scaler choice
    if scaler == "standard":
        sc = StandardScaler()
    elif scaler == "minmax":
        sc = MinMaxScaler(clip=True)
    elif scaler is None:
        sc = "passthrough"
    else:
        raise ValueError("scaler must be 'standard' or 'minmax' or None")

    # pipeline for skewed columns
    if use_log:
        skewed_pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            FunctionTransformer(np.log1p,feature_names_out="one-to-one"),
            sc
        )
    else:
        skewed_pipe = make_pipeline(SimpleImputer(strategy="median"), sc)

    # pipline for other numerical columnes (not skewed)
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), sc)

    # pipeline for categorical columns
    cat_pipe = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq, sparse_output=False)
    )
# ColumnTransformer
    col_trans = ColumnTransformer([
        ("skewed", skewed_pipe, skewed_cols),
        ("num", num_pipe, other_num),
        ("cat", cat_pipe, cat_cols)
    ], remainder="drop")

    return Pipeline([
        ("features", FunctionTransformer(add_simple_features)),
        ("prep", col_trans)
    ])


def make_phase3_preprocessor():
    """for unsupervised learning (phase 3)"""
    p3_cols = ["LeadTime", "total_nights", "total_guests", "weekend_ratio", "IsRepeatedGuest"]
    ct = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), p3_cols)
    ], remainder="drop")
    return Pipeline([
        ("features", FunctionTransformer(add_simple_features)),
        ("prep", ct)
    ])