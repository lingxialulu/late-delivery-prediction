"""Train and evaluate late-delivery models for Olist orders.

Run: .venv/bin/python late_delivery.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "outputs"
SEED = 42

TRAIN_END = "2018-04-01"  # train: [2017-01-01, 2018-04-01)
VAL_END = "2018-06-01"    # val:   [2018-04-01, 2018-06-01)
TEST_END = "2018-09-01"   # test:  [2018-06-01, 2018-09-01)

SMOOTHING = 10                     # pseudo-orders pulling a seller's rate towards the global rate
RECENT_WINDOW = pd.Timedelta(days=90)

BASE_NUMERIC = [
    "promised_days", "purchase_hour", "purchase_dow", "purchase_month",
    "n_items", "n_sellers", "total_price", "total_freight", "freight_ratio",
    "total_weight_g", "total_volume_cm3", "max_distance_km", "cross_state",
    "payment_installments", "n_payments",
]
SELLER_NUMERIC = [
    "seller_hist_n", "seller_late_rate", "seller_recent_n", "seller_recent_late_rate",
]
CATEGORICAL = ["customer_state", "seller_state", "category", "payment_type"]

FEATURE_SETS = {
    "base": BASE_NUMERIC,
    "base+seller": BASE_NUMERIC + SELLER_NUMERIC,
}


def read(name, **kw):
    """Load one Olist table from the data folder.

    Args:
        name (str): Table name in ``olist_<name>_dataset.csv``, e.g.
            ``"orders"``.
        **kw: Keyword arguments passed to ``pandas.read_csv``.

    Returns:
        pandas.DataFrame: The table.
    """
    return pd.read_csv(DATA / f"olist_{name}_dataset.csv", **kw)


def haversine_km(lat1, lng1, lat2, lng2):
    """Compute the great-circle distance between two points.

    Args:
        lat1 (float | array-like): First point's latitude, degrees.
        lng1 (float | array-like): First point's longitude, degrees.
        lat2 (float | array-like): Second point's latitude, degrees.
        lng2 (float | array-like): Second point's longitude, degrees.

    Returns:
        float | numpy.ndarray: Distance in km; NaN where any input is
            NaN.
    """
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def outcome_events(delivered, items):
    """Build the time-ordered log of past order outcomes per seller.

    An on-time order's outcome is known at delivery; a late order's at
    midnight after its estimated date, when it is visibly overdue.

    Args:
        delivered (pandas.DataFrame): Delivered orders with ``late``,
            ``order_delivered_customer_date`` and
            ``order_estimated_delivery_date``.
        items (pandas.DataFrame): Order items with ``order_id`` and
            ``seller_id``.

    Returns:
        pandas.DataFrame: One row per (order, seller), sorted by
            ``known_at``, with running counts ``cum_n`` and
            ``cum_late`` per seller and ``g_n`` and ``g_late`` overall.
    """
    ev = items[["order_id", "seller_id"]].drop_duplicates().merge(
        delivered[["order_id", "late", "order_delivered_customer_date", "order_estimated_delivery_date"]],
        on="order_id")
    ev["known_at"] = ev["order_delivered_customer_date"].where(
        ev["late"] == 0, ev["order_estimated_delivery_date"] + pd.Timedelta(days=1))
    ev = ev.sort_values("known_at", kind="stable").reset_index(drop=True)
    ev["cum_n"] = ev.groupby("seller_id").cumcount() + 1
    ev["cum_late"] = ev.groupby("seller_id")["late"].cumsum()
    ev["g_n"] = np.arange(1, len(ev) + 1)
    ev["g_late"] = ev["late"].cumsum()
    return ev


def counts_before(queries, ev, time_col, by_seller):
    """Count past outcomes known strictly before each query time.

    Args:
        queries (pandas.DataFrame): Rows to look up; needs ``time_col``
            and, if ``by_seller``, ``seller_id``.
        ev (pandas.DataFrame): Outcome log from ``outcome_events``.
        time_col (str): Column of ``queries`` holding the cutoff time.
        by_seller (bool): Count only the row's seller if True, all
            sellers if False.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Number of known outcomes
            and number of late ones, aligned with ``queries`` rows; 0
            when there are none.
    """
    q = queries.sort_values(time_col, kind="stable")
    cols = ["known_at", "seller_id", "cum_n", "cum_late"] if by_seller else ["known_at", "g_n", "g_late"]
    r = pd.merge_asof(q, ev[cols].rename(columns={"known_at": "_k"}), left_on=time_col, right_on="_k",
                      by="seller_id" if by_seller else None, allow_exact_matches=False, direction="backward")
    r = r.set_index(q.index).loc[queries.index]
    if by_seller:
        return r["cum_n"].fillna(0).to_numpy(), r["cum_late"].fillna(0).to_numpy()
    return r["g_n"].fillna(0).to_numpy(), r["g_late"].fillna(0).to_numpy()


def seller_history_features(orders, delivered, items):
    """Compute seller history from outcomes known at purchase time.

    Rates are smoothed towards the overall late rate known at the same
    moment, using ``SMOOTHING`` pseudo-orders. For multi-seller orders
    the highest rate and the smallest count are kept.

    Args:
        orders (pandas.DataFrame): Orders to describe, with ``order_id``
            and ``order_purchase_timestamp``.
        delivered (pandas.DataFrame): All delivered orders with
            ``late``; the pool of past outcomes.
        items (pandas.DataFrame): Raw order items with ``order_id`` and
            ``seller_id``.

    Returns:
        pandas.DataFrame: One row per ``order_id`` with
            ``seller_hist_n``, ``seller_late_rate``, ``seller_recent_n``
            and ``seller_recent_late_rate`` (last ``RECENT_WINDOW``).
    """
    ev = outcome_events(delivered, items)
    q = items[["order_id", "seller_id"]].drop_duplicates().merge(
        orders[["order_id", "order_purchase_timestamp"]], on="order_id").reset_index(drop=True)
    q["t"] = q["order_purchase_timestamp"]
    q["t_recent"] = q["t"] - RECENT_WINDOW

    g_n, g_late = counts_before(q, ev, "t", by_seller=False)
    prior = np.where(g_n > 0, g_late / np.maximum(g_n, 1), 0.05)

    n_all, late_all = counts_before(q, ev, "t", by_seller=True)
    n_old, late_old = counts_before(q, ev, "t_recent", by_seller=True)
    n_rec, late_rec = n_all - n_old, late_all - late_old

    q["seller_hist_n"] = n_all
    q["seller_late_rate"] = (late_all + SMOOTHING * prior) / (n_all + SMOOTHING)
    q["seller_recent_n"] = n_rec
    q["seller_recent_late_rate"] = (late_rec + SMOOTHING * prior) / (n_rec + SMOOTHING)

    # Multi-seller orders (~1%): take the riskiest seller and the least-known seller.
    return q.groupby("order_id").agg(
        seller_hist_n=("seller_hist_n", "min"),
        seller_late_rate=("seller_late_rate", "max"),
        seller_recent_n=("seller_recent_n", "min"),
        seller_recent_late_rate=("seller_recent_late_rate", "max"),
    )


def build_dataset():
    """Build the modelling table of delivered orders.

    Keeps delivered orders bought from Jan 2017 up to ``TEST_END`` whose
    estimated date is not after the last delivery in the data. ``late``
    is 1 when the delivery date is after the estimated date.

    Args:
        None.

    Returns:
        pandas.DataFrame: One row per order with ``order_id``,
            ``order_purchase_timestamp``, ``late`` and the
            ``BASE_NUMERIC``, ``SELLER_NUMERIC`` and ``CATEGORICAL``
            features.
    """
    dates = ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]
    orders = read("orders", parse_dates=dates)
    snapshot = orders["order_delivered_customer_date"].max()

    # All delivered orders (any date) form the pool of past outcomes for seller history.
    delivered = orders[(orders["order_status"] == "delivered")
                       & orders["order_delivered_customer_date"].notna()].copy()
    # Label: estimated date is midnight, so compare calendar dates.
    delivered["late"] = (delivered["order_delivered_customer_date"].dt.normalize()
                         > delivered["order_estimated_delivery_date"]).astype(int)

    orders = delivered[
        (delivered["order_purchase_timestamp"] >= "2017-01-01")
        & (delivered["order_purchase_timestamp"] < TEST_END)
        # drop orders whose promised date is after the data ends: lateness not observable
        & (delivered["order_estimated_delivery_date"] <= snapshot)
    ].copy()

    p = orders["order_purchase_timestamp"]
    orders["promised_days"] = (orders["order_estimated_delivery_date"] - p).dt.total_seconds() / 86400
    orders["purchase_hour"] = p.dt.hour
    orders["purchase_dow"] = p.dt.dayofweek
    orders["purchase_month"] = p.dt.month

    # Zip-prefix centroids for distance.
    geo = read("geolocation").groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].mean()

    customers = read("customers").set_index("customer_id")
    orders = orders.join(customers[["customer_zip_code_prefix", "customer_state"]], on="customer_id")
    orders = orders.join(geo.add_prefix("cust_"), on="customer_zip_code_prefix")

    items_raw = read("order_items")
    seller_hist = seller_history_features(orders, delivered, items_raw)

    # Item-level features, aggregated to order.
    products = read("products")
    products["volume_cm3"] = products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
    trans = pd.read_csv(DATA / "product_category_name_translation.csv", encoding="utf-8-sig")
    products = products.merge(trans, on="product_category_name", how="left")
    sellers = read("sellers")

    items = (
        items_raw.merge(products[["product_id", "product_weight_g", "volume_cm3", "product_category_name_english"]],
                        on="product_id", how="left")
        .merge(sellers[["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id", how="left")
        .join(geo.add_prefix("sell_"), on="seller_zip_code_prefix")
        .merge(orders[["order_id", "customer_state", "cust_geolocation_lat", "cust_geolocation_lng"]],
               on="order_id", how="inner")
    )
    items["distance_km"] = haversine_km(items["cust_geolocation_lat"], items["cust_geolocation_lng"],
                                        items["sell_geolocation_lat"], items["sell_geolocation_lng"])
    items["is_cross_state"] = (items["seller_state"] != items["customer_state"]).astype(int)

    g = items.groupby("order_id")
    agg = pd.DataFrame({
        "n_items": g.size(),
        "n_sellers": g["seller_id"].nunique(),
        "total_price": g["price"].sum(),
        "total_freight": g["freight_value"].sum(),
        "total_weight_g": g["product_weight_g"].sum(min_count=1),
        "total_volume_cm3": g["volume_cm3"].sum(min_count=1),
        "max_distance_km": g["distance_km"].max(),
        "cross_state": g["is_cross_state"].max(),
    })
    agg["freight_ratio"] = agg["total_freight"] / agg["total_price"]
    # Category and seller state of the most expensive item.
    main = items.sort_values("price", ascending=False).drop_duplicates("order_id").set_index("order_id")
    agg["category"] = main["product_category_name_english"]
    agg["seller_state"] = main["seller_state"]

    # Payments: main type (largest value), max installments, count.
    pay = read("order_payments")
    pg = pay.groupby("order_id")
    pay_agg = pd.DataFrame({
        "payment_installments": pg["payment_installments"].max(),
        "n_payments": pg.size(),
        "payment_type": pay.sort_values("payment_value", ascending=False)
                           .drop_duplicates("order_id").set_index("order_id")["payment_type"],
    })

    df = orders.join(agg, on="order_id", how="inner").join(pay_agg, on="order_id").join(seller_hist, on="order_id")
    cols = ["order_id", "order_purchase_timestamp", "late"] + BASE_NUMERIC + SELLER_NUMERIC + CATEGORICAL
    return df[cols].reset_index(drop=True)


def split(df):
    """Split orders by purchase date into train, validation and test.

    Args:
        df (pandas.DataFrame): Orders with ``order_purchase_timestamp``.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]:
            Train (before ``TRAIN_END``), validation (until ``VAL_END``)
            and test (until ``TEST_END``) rows.
    """
    t = df["order_purchase_timestamp"]
    return df[t < TRAIN_END], df[(t >= TRAIN_END) & (t < VAL_END)], df[(t >= VAL_END) & (t < TEST_END)]


def metrics(y, pred, score=None):
    """Compute confusion-matrix counts and classification metrics.

    Args:
        y (array-like): True labels, 1 = late.
        pred (array-like): Predicted labels, 1 = flagged as late.
        score (array-like | None): Risk scores for ROC-AUC and PR-AUC;
            None leaves both as NaN.

    Returns:
        dict[str, float]: ``TN``, ``FP``, ``FN``, ``TP``,
            ``precision``, ``recall``, ``F1``, ``ROC_AUC``, ``PR_AUC``.
    """
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        # threshold-free ranking quality (models only)
        "ROC_AUC": roc_auc_score(y, score) if score is not None else np.nan,
        "PR_AUC": average_precision_score(y, score) if score is not None else np.nan,
    }


def best_threshold(y, score, candidates):
    """Pick the score cutoff that maximises F1.

    Args:
        y (array-like): True labels, 1 = late.
        score (numpy.ndarray): Risk scores; flagged when >= cutoff.
        candidates (Sequence[float]): Cutoffs to try.

    Returns:
        float: Best cutoff; the first one wins ties.
    """
    f1s = [f1_score(y, (score >= c).astype(int), zero_division=0) for c in candidates]
    return candidates[int(np.argmax(f1s))]


def make_models(numeric):
    """Create the two unfitted, class-weighted model pipelines.

    Args:
        numeric (list[str]): Numeric feature columns; ``CATEGORICAL``
            columns are always added.

    Returns:
        dict[str, sklearn.pipeline.Pipeline]: ``"Logistic regression"``
            and ``"Gradient boosting"`` pipelines.
    """
    n_num = len(numeric)
    logreg = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), CATEGORICAL),
        ])),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])
    gboost = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", numeric),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                   encoded_missing_value=-1), CATEGORICAL),
        ])),
        ("clf", HistGradientBoostingClassifier(
            categorical_features=list(range(n_num, n_num + len(CATEGORICAL))),
            class_weight="balanced", learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=SEED)),
    ])
    return {"Logistic regression": logreg, "Gradient boosting": gboost}


CAPACITIES = [0.05, 0.10, 0.20]
RULE = "Rule: short promised window"


def flag_top(score, share):
    """Flag the highest-scoring share of orders.

    Args:
        score (numpy.ndarray): Risk scores, higher = riskier.
        share (float): Fraction of orders to flag, 0-1.

    Returns:
        numpy.ndarray: 0/1 flags with exactly ``round(share * n)`` ones.
    """
    k = int(round(share * len(score)))
    flags = np.zeros(len(score), int)
    flags[np.argsort(-score, kind="stable")[:k]] = 1
    return flags


def capacity_report(scores, y_val, y_test, n_boot=2000):
    """Compare methods that each flag the same share of orders.

    For each share in ``CAPACITIES``, flags the top-scoring orders in
    each split. On test, a paired bootstrap over orders gives a 95%
    interval for each method's precision minus the promised-window
    rule's; flags are kept fixed, not re-ranked, in each resample.

    Args:
        scores (dict[str, tuple[numpy.ndarray, numpy.ndarray]]): Method
            name to (validation, test) risk scores; must include
            ``RULE``.
        y_val (numpy.ndarray): Validation labels, 1 = late.
        y_test (numpy.ndarray): Test labels, 1 = late.
        n_boot (int): Number of bootstrap resamples.

    Returns:
        None. Prints both tables and writes
            ``outputs/capacity_results.csv``.
    """
    rows = []
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, len(y_test), size=(n_boot, len(y_test)))
    for share in CAPACITIES:
        rule_test_flags = flag_top(scores[RULE][1], share)
        for method, (s_val, s_test) in scores.items():
            for split_name, y, s in [("val", y_val, s_val), ("test", y_test, s_test)]:
                flags = flag_top(s, share)
                m = metrics(y, flags)
                row = {"share": share, "method": method, "split": split_name,
                       **{k: m[k] for k in ["TN", "FP", "FN", "TP", "precision", "recall", "F1"]},
                       "lift": m["precision"] / y.mean()}
                if split_name == "test":
                    # paired bootstrap: precision difference vs the rule on resampled orders
                    tp_m = (flags[boot_idx] * y[boot_idx]).sum(1) / flags[boot_idx].sum(1)
                    tp_r = (rule_test_flags[boot_idx] * y[boot_idx]).sum(1) / rule_test_flags[boot_idx].sum(1)
                    lo, hi = np.percentile(tp_m - tp_r, [2.5, 97.5])
                    row["prec_diff_vs_rule"] = m["precision"] - metrics(y, rule_test_flags)["precision"]
                    row["diff_95ci"] = f"[{lo:+.3f}, {hi:+.3f}]"
                rows.append(row)
    cap = pd.DataFrame(rows)
    cap.to_csv(OUT / "capacity_results.csv", index=False)
    for split_name in ["val", "test"]:
        print(f"\n=== CAPACITY-BASED: {split_name.upper()} (flag top share of orders) ===")
        part = cap[cap["split"] == split_name].drop(columns="split")
        if split_name == "val":
            part = part.drop(columns=["prec_diff_vs_rule", "diff_95ci"])
        print(part.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
    print(f"Saved {OUT / 'capacity_results.csv'}")


def main():
    """Run the pipeline: data, baselines, models and comparisons.

    Args:
        None.

    Returns:
        None. Prints results and writes ``outputs/results.csv`` and
            ``outputs/capacity_results.csv``.
    """
    OUT.mkdir(exist_ok=True)
    df = build_dataset()
    train, val, test = split(df)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:5s}: {len(part):6d} orders, late rate {part['late'].mean():.3f}, "
              f"no seller history {(part['seller_hist_n'] == 0).mean():.1%}")

    rows = []

    def record(method, features, rule, val_pred, test_pred, val_score=None, test_score=None):
        """Append validation and test metrics for a method to ``rows``.

        Args:
            method (str): Method name.
            features (str): Feature-set name, or ``"-"`` for rules.
            rule (str): Readable decision rule.
            val_pred (array-like): Validation 0/1 predictions.
            test_pred (array-like): Test 0/1 predictions.
            val_score (array-like | None): Validation scores for AUCs.
            test_score (array-like | None): Test scores for AUCs.

        Returns:
            None. Appends two rows to ``rows``.
        """
        for split_name, y, pred, score in [("val", val["late"], val_pred, val_score),
                                           ("test", test["late"], test_pred, test_score)]:
            rows.append({"method": method, "features": features, "rule": rule, "split": split_name,
                         **metrics(y, pred, score)})

    # Baseline 1: everything on time.
    record("Baseline: always on time", "-", "predict 0", np.zeros(len(val), int), np.zeros(len(test), int))

    # Baseline 2: short promised window -> flag late. Cutoff tuned on validation.
    # Score = -promised_days so "score >= c" means "promised_days <= -c".
    days = np.arange(3, 41)
    c = best_threshold(val["late"], -val["promised_days"].values, -days)
    record("Baseline: short promised window", "-", f"promised_days <= {-c}",
           (val["promised_days"] <= -c).astype(int), (test["promised_days"] <= -c).astype(int))

    # Baseline 3: seller and customer in different states.
    record("Baseline: cross-state", "-", "any seller in another state",
           val["cross_state"].astype(int), test["cross_state"].astype(int))

    # Risk scores for capacity-based comparison (higher = riskier).
    rng = np.random.default_rng(SEED)
    scores = {
        "Random (reference)": (rng.random(len(val)), rng.random(len(test))),
        "Rule: short promised window": (-val["promised_days"].to_numpy(), -test["promised_days"].to_numpy()),
        # binary rule: ties among cross-state orders broken at random
        "Rule: cross-state": (val["cross_state"].to_numpy() + rng.random(len(val)) * 1e-3,
                              test["cross_state"].to_numpy() + rng.random(len(test)) * 1e-3),
    }

    # Models: fit on train, tune probability cutoff on validation, evaluate on test once.
    for fs_name, numeric in FEATURE_SETS.items():
        X_cols = numeric + CATEGORICAL
        for name, model in make_models(numeric).items():
            model.fit(train[X_cols], train["late"])
            p_val = model.predict_proba(val[X_cols])[:, 1]
            p_test = model.predict_proba(test[X_cols])[:, 1]
            t = best_threshold(val["late"], p_val, np.round(np.arange(0.05, 0.96, 0.01), 2))
            record(name, fs_name, f"p >= {t:.2f}", (p_val >= t).astype(int), (p_test >= t).astype(int),
                   p_val, p_test)
            scores[f"{name} ({fs_name})"] = (p_val, p_test)

    capacity_report(scores, val["late"].to_numpy(), test["late"].to_numpy())

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 250)
    for split_name in ["val", "test"]:
        print(f"\n=== {split_name.upper()} ===")
        print(res[res["split"] == split_name].drop(columns="split")
              .to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
    print(f"\nSaved {OUT / 'results.csv'}")


if __name__ == "__main__":
    main()
