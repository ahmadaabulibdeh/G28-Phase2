import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder

SEED = 2026
N_FOLDS = 5
DATA_DIR = Path("data")

NUM = ["LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "StaysInWeekendNights",
       "StaysInWeekNights", "Adults", "Children", "Babies", "IsRepeatedGuest",
       "PreviousCancellations", "PreviousBookingsNotCanceled",
       "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
CAT = ["hotel", "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
       "DistributionChannel", "ReservedRoomType", "DepositType", "Agent", "CustomerType"]
NEW = ["total_guests", "guest_nights", "is_weekend_arrival", "has_special_requests"]

FORBIDDEN = ["ADR", "adr_per_guest", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
             "AssignedRoomType", "BookingChanges", "DaysInWaitingList", "Company",
             "record_id", "duplicate_group"]


def load_data():
    h1 = pd.read_csv(DATA_DIR / "H1.csv")
    h2 = pd.read_csv(DATA_DIR / "H2.csv")
    df = pd.concat([h1, h2], ignore_index=True)

    df["duplicate_group"] = df.groupby(list(h1.columns), dropna=False).ngroup()

    for col in df.columns[df.dtypes.map(lambda t: not pd.api.types.is_numeric_dtype(t))]:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["NULL", "nan", ""]), col] = np.nan

    n1 = len(h1)
    df["hotel"] = ["H1_Resort"] * n1 + ["H2_City"] * len(h2)
    df["record_id"] = [f"H1_{i + 1:05d}" for i in range(n1)] + \
                      [f"H2_{i + 1:05d}" for i in range(len(h2))]
    assert len(df) == 119390
    assert df["duplicate_group"].nunique() == 87396
    return df


def make_split(df):
    rng = np.random.RandomState(SEED)
    groups = df.groupby("duplicate_group").agg(hotel=("hotel", "first"),
                                               canceled=("IsCanceled", "first"))
    groups["strat"] = groups["hotel"] + "_" + groups["canceled"].astype(str)

    dev_groups = []
    for _, part in groups.groupby("strat"):
        ids = part.index.to_numpy().copy()
        rng.shuffle(ids)
        dev_groups.extend(ids[: int(round(0.8 * len(ids)))])

    is_dev = df["duplicate_group"].isin(set(dev_groups))
    return df[is_dev].copy(), df[~is_dev].copy()


def add_folds(dev):
    dev = dev.sort_values("record_id").reset_index(drop=True)
    dev["fold"] = -1
    for k, (_, val_idx) in enumerate(GroupKFold(N_FOLDS).split(dev, groups=dev["duplicate_group"])):
        dev.loc[val_idx, "fold"] = k
    return dev


def make_subset(dev, max_rows=10000, seed=SEED):
    rng = np.random.RandomState(seed)
    sizes = dev.groupby("duplicate_group").size()
    hotel_of = dev.groupby("duplicate_group")["hotel"].first()
    chosen = []
    for hotel in ["H1_Resort", "H2_City"]:
        share = (dev["hotel"] == hotel).mean()
        cap, total = int(max_rows * share), 0
        for g in rng.permutation(sizes[hotel_of == hotel].index.to_numpy()):
            if total + sizes[g] <= cap:
                chosen.append(g)
                total += sizes[g]
    return dev[dev["duplicate_group"].isin(chosen)].copy()


def make_X(d):
    d = d.copy()
    d["Children"] = d["Children"].fillna(0)
    d["Country"] = d["Country"].fillna("Unknown")
    d["Agent"] = d["Agent"].fillna("No_Agent")
    d["total_guests"] = d["Adults"] + d["Children"] + d["Babies"]
    d["guest_nights"] = d["total_guests"] * (d["StaysInWeekendNights"] + d["StaysInWeekNights"])
    months = ["January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December"]
    date = pd.to_datetime(dict(year=d["ArrivalDateYear"],
                               month=d["ArrivalDateMonth"].map({m: i + 1 for i, m in enumerate(months)}),
                               day=d["ArrivalDateDayOfMonth"]), errors="coerce")
    d["is_weekend_arrival"] = date.dt.weekday.isin([4, 5]).astype(int)
    d["has_special_requests"] = (d["TotalOfSpecialRequests"] > 0).astype(int)
    X = d[NUM + NEW + CAT]
    assert not (set(X.columns) & set(FORBIDDEN))
    return X


def feature_sets(X):
    corr = X[NUM + NEW].corr()
    absorbed = [c for c in NUM if any(abs(corr.loc[c, n]) > 0.6 for n in NEW)]
    num_reduced = [c for c in NUM + NEW if c not in absorbed]
    return {"original": (NUM, CAT), "engineered": (NUM + NEW, CAT),
            "reduced": (num_reduced, CAT)}, absorbed


def make_preprocessor(num_cols, cat_cols, scale="standard", min_freq=0.01):
    steps = [SimpleImputer(strategy="median")]
    if scale == "standard":
        steps.append(StandardScaler())
    elif scale == "minmax":
        steps.append(MinMaxScaler())
    onehot = OneHotEncoder(drop="first", min_frequency=min_freq,
                           handle_unknown="infrequent_if_exist", sparse_output=False)
    return ColumnTransformer([("num", make_pipeline(*steps), num_cols),
                              ("cat", onehot, cat_cols)])


def run_cv(model, X, y, folds, num_cols, cat_cols, scale="standard"):
    preds = np.zeros(len(y))
    times = []
    for k in range(N_FOLDS):
        train, valid = folds != k, folds == k
        pipe = make_pipeline(make_preprocessor(num_cols, cat_cols, scale), model)
        t0 = time.time()
        pipe.fit(X[train], y[train])
        times.append(time.time() - t0)
        preds[valid.to_numpy()] = pipe.predict(X[valid])
    return preds, times


def reg_metrics(y, p):
    err = np.asarray(y) - np.asarray(p)
    y = np.asarray(y)
    return {"MAE": np.abs(err).mean(),
            "RMSE": np.sqrt((err ** 2).mean()),
            "R2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "MedAE": np.median(np.abs(err)),
            "negative_preds": int((np.asarray(p) < 0).sum())}
```[cite: 1]