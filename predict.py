"""Score one order's late-delivery risk from purchase-time data.

Run .venv/bin/python predict.py for examples and a consistency check.
"""

import math
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import late_delivery as L

MODEL_PATH = Path(__file__).parent / "outputs" / "late_risk_model.pkl"

BRAZIL_STATES = {
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA",
    "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO",
}
MAX_PROMISED_DAYS = 180  # beyond this the input is almost certainly an error
HIGH_PCT, ELEVATED_PCT = 90, 80  # top 10% -> high, top 20% -> elevated

_artifact = None


# --------------------------------------------------------------------------- model file
def build_artifact(path=MODEL_PATH):
    """Train the model on the training period and save it with lookups.

    Args:
        path (pathlib.Path): Pickle file to write; overwritten.

    Returns:
        dict: Fitted ``model``, its ``features``, sorted Jun-Aug 2018
            ``reference_scores``, ``zip_centroids``, the Portuguese to
            English category map, and the categories, payment types and
            states seen in training.
    """
    df = L.build_dataset()
    train, _, test = L.split(df)
    X_cols = L.BASE_NUMERIC + L.CATEGORICAL
    model = L.make_models(L.BASE_NUMERIC)["Logistic regression"]
    model.fit(train[X_cols], train["late"])

    geo = (L.read("geolocation").groupby("geolocation_zip_code_prefix")
           [["geolocation_lat", "geolocation_lng"]].mean())
    trans = pd.read_csv(L.DATA / "product_category_name_translation.csv", encoding="utf-8-sig")

    artifact = {
        "model": model,
        "features": X_cols,
        "reference_scores": np.sort(model.predict_proba(test[X_cols])[:, 1]),  # Jun-Aug 2018
        "zip_centroids": {int(z): (r.geolocation_lat, r.geolocation_lng) for z, r in geo.iterrows()},
        "pt_to_en_category": dict(zip(trans["product_category_name"], trans["product_category_name_english"])),
        "known_categories": set(train["category"].dropna()),
        "known_payment_types": set(train["payment_type"].dropna()),
        "known_states": set(train["customer_state"].dropna()) | set(train["seller_state"].dropna()),
    }
    path.parent.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(artifact, f)
    return artifact


def _load():
    # The file is produced locally by build_artifact(); never load a pickle from an untrusted source.
    """Return the model artifact, building and caching it on first use.

    Args:
        None.

    Returns:
        dict: The artifact from ``build_artifact``.
    """
    global _artifact
    if _artifact is None:
        if not MODEL_PATH.exists():
            build_artifact()
        with open(MODEL_PATH, "rb") as f:
            _artifact = pickle.load(f)
    return _artifact


# --------------------------------------------------------------------------- input cleaning
def _missing(v):
    """Tell whether a value counts as missing.

    Args:
        v (Any): Value to test.

    Returns:
        bool: True for None, NaN or a blank string.
    """
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def _timestamp(order, key):
    """Parse a required date field of an order.

    Args:
        order (dict): Raw order.
        key (str): Field name to read.

    Returns:
        pandas.Timestamp: Parsed time; a timezone is dropped, keeping
            the wall-clock time.

    Raises:
        ValueError: If the field is missing or not a valid date.
    """
    v = order.get(key)
    if _missing(v):
        raise ValueError(f"'{key}' is required")
    try:
        ts = pd.Timestamp(v)
    except (ValueError, TypeError):
        raise ValueError(f"'{key}' is not a valid date/time: {v!r}") from None
    if pd.isna(ts):
        raise ValueError(f"'{key}' is not a valid date/time: {v!r}")
    return ts.tz_localize(None) if ts.tzinfo else ts


def _number(value, name, warnings, required=False, minimum=None, strictly_positive=False):
    """Validate and convert a numeric field.

    Args:
        value (Any): Raw value; numeric strings are accepted.
        name (str): Field label used in messages.
        warnings (list[str]): Collects warnings; appended in place.
        required (bool): Raise instead of warning when missing.
        minimum (float | None): Smallest allowed value, if any.
        strictly_positive (bool): Require a value above 0.

    Returns:
        float: The value, or NaN if missing and not required.

    Raises:
        ValueError: If required and missing, non-numeric, a bool,
            infinite or out of range.
    """
    if _missing(value):
        if required:
            raise ValueError(f"'{name}' is required")
        warnings.append(f"{name} missing - filled with the training median")
        return np.nan
    if isinstance(value, bool):
        raise ValueError(f"'{name}' must be a number, got {value!r}")
    try:
        x = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"'{name}' must be a number, got {value!r}") from None
    if math.isnan(x) or math.isinf(x):
        raise ValueError(f"'{name}' must be a finite number, got {value!r}")
    if strictly_positive and x <= 0:
        raise ValueError(f"'{name}' must be greater than 0, got {value!r}")
    if minimum is not None and x < minimum:
        raise ValueError(f"'{name}' must be at least {minimum}, got {value!r}")
    return x


def _state(value, name, warnings, art):
    """Normalise a Brazilian state code.

    Args:
        value (Any): Raw state code, any case.
        name (str): Field label used in warnings.
        warnings (list[str]): Collects warnings; appended in place.
        art (dict): Model artifact from ``_load``.

    Returns:
        str | float: Upper-case code, or NaN if missing or invalid. A
            valid code unseen in training is returned with a warning.
    """
    if _missing(value):
        warnings.append(f"{name} missing - treated as unknown")
        return np.nan
    s = str(value).strip().upper()
    if s not in BRAZIL_STATES:
        warnings.append(f"{name} {value!r} is not a Brazilian state code - treated as unknown")
        return np.nan
    if s not in art["known_states"]:
        warnings.append(f"{name} {s} not seen in training - treated as unknown")
    return s


def _zip(value, name, warnings, art):
    """Look up the centroid of a zip prefix.

    Args:
        value (Any): Raw zip prefix; only the first 5 characters count.
        name (str): Field label used in warnings.
        warnings (list[str]): Collects warnings; appended in place.
        art (dict): Model artifact from ``_load``.

    Returns:
        tuple[float, float] | None: (latitude, longitude), or None if
            missing, malformed or unknown.
    """
    if _missing(value):
        warnings.append(f"{name} missing - distance unknown")
        return None
    try:
        z = int(str(value).strip()[:5])
    except ValueError:
        warnings.append(f"{name} {value!r} is not a zip prefix - distance unknown")
        return None
    if z not in art["zip_centroids"]:
        warnings.append(f"{name} {value!r} not found in geolocation data - distance unknown")
        return None
    return art["zip_centroids"][z]


def _category(value, warnings, art):
    """Normalise a product category to its English name.

    Args:
        value (Any): Category in Portuguese or English, any case.
        warnings (list[str]): Collects warnings; appended in place.
        art (dict): Model artifact from ``_load``.

    Returns:
        str | float: English category, or NaN if missing. An unseen
            name is returned normalised, with a warning.
    """
    if _missing(value):
        warnings.append("category missing - treated as unknown")
        return np.nan
    c = str(value).strip().lower().replace(" ", "_")
    c = art["pt_to_en_category"].get(c, c)  # accept Portuguese or English names
    if c not in art["known_categories"]:
        warnings.append(f"category {value!r} not seen in training - treated as unknown")
    return c


# --------------------------------------------------------------------------- features
def order_features(order):
    """Turn a raw order into the model's feature row.

    Args:
        order (dict): Raw order in the format ``predict_late_risk``
            takes.

    Returns:
        tuple[dict, list[str]]: Feature values keyed by column name,
            and warnings about inputs that were worked around.

    Raises:
        ValueError: If the input makes a prediction meaningless, e.g.
            missing dates, an estimated date before purchase, no items
            or a non-positive price.
    """
    if not isinstance(order, dict):
        raise ValueError(f"order must be a dict, got {type(order).__name__}")
    art = _load()
    warnings = []

    purchase = _timestamp(order, "purchase_timestamp")
    estimated = _timestamp(order, "estimated_delivery_date")
    promised_days = (estimated - purchase).total_seconds() / 86400
    if promised_days < 0:
        raise ValueError(f"estimated_delivery_date ({estimated.date()}) is before "
                         f"purchase_timestamp ({purchase.date()})")
    if promised_days > MAX_PROMISED_DAYS:
        raise ValueError(f"promised window of {promised_days:.0f} days is implausible (> {MAX_PROMISED_DAYS})")
    if promised_days < 1:
        warnings.append(f"promised window under 1 day ({promised_days:.1f}) - far outside training data")

    customer_state = _state(order.get("customer_state"), "customer_state", warnings, art)
    cust_geo = _zip(order.get("customer_zip_prefix"), "customer_zip_prefix", warnings, art)

    items = order.get("items")
    if not isinstance(items, (list, tuple)) or len(items) == 0:
        raise ValueError("'items' must be a non-empty list of item dicts")

    rows = []
    for i, it in enumerate(items, start=1):
        if not isinstance(it, dict):
            raise ValueError(f"item {i} must be a dict")
        w = []
        price = _number(it.get("price"), f"item {i} price", w, required=True, strictly_positive=True)
        freight = _number(it.get("freight_value"), f"item {i} freight_value", w, required=True, minimum=0)
        weight = _number(it.get("weight_g"), f"item {i} weight_g", w, minimum=0)
        dims = [_number(it.get(k), f"item {i} {k}", w, minimum=0)
                for k in ("length_cm", "height_cm", "width_cm")]
        seller_state = _state(it.get("seller_state"), f"item {i} seller_state", w, art)
        sell_geo = _zip(it.get("seller_zip_prefix"), f"item {i} seller_zip_prefix", w, art)
        category = _category(it.get("category"), w, art)
        warnings.extend(w)
        distance = (L.haversine_km(*cust_geo, *sell_geo) if cust_geo and sell_geo else np.nan)
        seller_key = it.get("seller_id") or (seller_state, it.get("seller_zip_prefix"))
        rows.append(dict(price=price, freight=freight, weight=weight, volume=np.prod(dims),
                         seller_state=seller_state, category=category, distance=distance,
                         seller_key=str(seller_key)))
    items_df = pd.DataFrame(rows)

    # Cross-state: 1 if any seller's state differs from the customer's. As in training
    # (where NaN != state is True), a missing state on either side counts as different.
    cross_state = float(any(pd.isna(s) or pd.isna(customer_state) or s != customer_state
                            for s in items_df["seller_state"]))
    if pd.isna(customer_state) or items_df["seller_state"].isna().any():
        warnings.append("a state is missing - order counted as cross-state, as in training")

    payment_type = order.get("payment_type")
    if _missing(payment_type):
        warnings.append("payment_type missing - treated as unknown")
        payment_type = np.nan
    else:
        payment_type = str(payment_type).strip().lower()
        if payment_type not in art["known_payment_types"]:
            warnings.append(f"payment_type {payment_type!r} not seen in training - treated as unknown")
    # Missing (absent, None, NaN or blank) means a single payment in one installment.
    pay_counts = {}
    for key in ("payment_installments", "n_payments"):
        value = order.get(key)
        if _missing(value):
            if key in order:
                warnings.append(f"{key} missing - assumed 1")
            value = 1
        pay_counts[key] = _number(value, key, warnings, minimum=0 if key == "payment_installments" else 1)
    installments, n_payments = pay_counts["payment_installments"], pay_counts["n_payments"]

    main = items_df.loc[items_df["price"].idxmax()]
    total_price, total_freight = items_df["price"].sum(), items_df["freight"].sum()
    row = {
        "promised_days": promised_days,
        "purchase_hour": purchase.hour,
        "purchase_dow": purchase.dayofweek,
        "purchase_month": purchase.month,
        "n_items": len(items_df),
        "n_sellers": items_df["seller_key"].nunique(),
        "total_price": total_price,
        "total_freight": total_freight,
        "freight_ratio": total_freight / total_price,
        # same rule as training: NaN only if every item's value is missing
        "total_weight_g": items_df["weight"].sum(min_count=1),
        "total_volume_cm3": items_df["volume"].sum(min_count=1),
        "max_distance_km": items_df["distance"].max(),
        "cross_state": cross_state,
        "payment_installments": installments,
        "n_payments": n_payments,
        "customer_state": customer_state,
        "seller_state": main["seller_state"],
        "category": main["category"],
        "payment_type": payment_type,
    }
    return row, warnings


# --------------------------------------------------------------------------- public API
def predict_late_risk(order):
    """Score the late-delivery risk of one order at purchase time.

    Required keys: ``purchase_timestamp``, ``estimated_delivery_date``
    and ``items``, each item with ``price`` and ``freight_value``.
    Optional (imputed with a warning when missing): ``customer_state``,
    ``customer_zip_prefix``, ``payment_type``,
    ``payment_installments``, ``n_payments``, and per item
    ``seller_id``, ``seller_state``, ``seller_zip_prefix``,
    ``category``, ``weight_g``, ``length_cm``, ``height_cm`` and
    ``width_cm``.

    Args:
        order (dict): Raw order fields as above.

    Returns:
        dict: ``ok`` (bool) and, if scored, ``risk_score`` (0-1; ranks
            orders but is not a calibrated probability), ``percentile``
            (0-100 against Jun-Aug 2018 orders), ``risk_level``
            (``"high"`` top 10%, ``"elevated"`` top 20%, else
            ``"normal"``) and ``warnings``; if rejected, ``error``.
    """
    try:
        row, warnings = order_features(order)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    art = _load()
    X = pd.DataFrame([row])[art["features"]]
    score = float(art["model"].predict_proba(X)[0, 1])
    ref = art["reference_scores"]
    pct = 100 * np.searchsorted(ref, score, side="left") / len(ref)
    level = "high" if pct >= HIGH_PCT else "elevated" if pct >= ELEVATED_PCT else "normal"
    return {"ok": True, "risk_score": round(score, 3), "percentile": round(float(pct), 1),
            "risk_level": level, "warnings": warnings}


# --------------------------------------------------------------------------- examples
EXAMPLES = {
    "Typical SP-to-SP order, 3-week promise": {
        "purchase_timestamp": "2018-07-10 14:30", "estimated_delivery_date": "2018-07-31",
        "customer_state": "SP", "customer_zip_prefix": "01310", "payment_type": "credit_card",
        "payment_installments": 2,
        "items": [{"price": 89.9, "freight_value": 12.5, "seller_state": "SP", "seller_zip_prefix": "13023",
                   "category": "health_beauty", "weight_g": 400, "length_cm": 20, "height_cm": 10, "width_cm": 15}],
    },
    "Heavy SP-to-MA order, tight 6-day promise": {
        "purchase_timestamp": "2018-08-05 22:10", "estimated_delivery_date": "2018-08-11",
        "customer_state": "MA", "customer_zip_prefix": "65000", "payment_type": "boleto",
        "items": [{"price": 450.0, "freight_value": 95.0, "seller_state": "SP", "seller_zip_prefix": "13023",
                   "category": "moveis_decoracao", "weight_g": 15000, "length_cm": 80, "height_cm": 50, "width_cm": 60}],
    },
    "Missing values and unknown labels": {
        "purchase_timestamp": "2018-07-20 09:00", "estimated_delivery_date": "2018-08-10",
        "customer_state": "XX", "payment_type": "crypto",
        "items": [{"price": "59.90", "freight_value": 15, "seller_state": None, "category": "space_travel"}],
    },
    "Estimated date before purchase": {
        "purchase_timestamp": "2018-07-20", "estimated_delivery_date": "2018-07-15",
        "items": [{"price": 50, "freight_value": 10}],
    },
    "Bad price and unparseable date": {
        "purchase_timestamp": "next tuesday", "estimated_delivery_date": "2018-07-30",
        "items": [{"price": -5, "freight_value": 10}],
    },
    "No items": {"purchase_timestamp": "2018-07-20", "estimated_delivery_date": "2018-08-05", "items": []},
}


def check_matches_pipeline(n=200):
    """Check ``predict_late_risk`` against the batch pipeline.

    Rebuilds real test orders from the raw tables and compares their
    scores with the pipeline's, both rounded to 3 decimals.

    Args:
        n (int): Number of test orders to sample.

    Returns:
        None. Prints the largest score difference.
    """
    art = _load()
    df = L.build_dataset()
    _, _, test = L.split(df)
    sample = test.sample(n, random_state=L.SEED)
    orders = L.read("orders").set_index("order_id")
    cust = L.read("customers").set_index("customer_id")
    items = L.read("order_items").merge(L.read("products"), on="product_id", how="left") \
             .merge(L.read("sellers"), on="seller_id", how="left")
    pays = L.read("order_payments")
    expected = art["model"].predict_proba(sample[art["features"]])[:, 1]
    got = []
    for oid in sample["order_id"]:
        o, c = orders.loc[oid], cust.loc[orders.loc[oid, "customer_id"]]
        p = pays[pays["order_id"] == oid].sort_values("payment_value", ascending=False)
        got.append(predict_late_risk({
            "purchase_timestamp": o["order_purchase_timestamp"],
            "estimated_delivery_date": o["order_estimated_delivery_date"],
            "customer_state": c["customer_state"], "customer_zip_prefix": c["customer_zip_code_prefix"],
            "payment_type": p["payment_type"].iloc[0], "payment_installments": p["payment_installments"].max(),
            "n_payments": len(p),
            "items": [{"price": r.price, "freight_value": r.freight_value, "seller_id": r.seller_id,
                       "seller_state": r.seller_state, "seller_zip_prefix": r.seller_zip_code_prefix,
                       "category": r.product_category_name, "weight_g": r.product_weight_g,
                       "length_cm": r.product_length_cm, "height_cm": r.product_height_cm,
                       "width_cm": r.product_width_cm}
                      for r in items[items["order_id"] == oid].itertuples()],
        })["risk_score"])
    diff = np.abs(np.array(got) - np.round(expected, 3)).max()
    print(f"Pipeline consistency on {n} real test orders: max score difference {diff:.4f}")


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        print("Training and saving model ...")
        build_artifact()
    for name, order in EXAMPLES.items():
        print(f"\n{name}\n  -> {predict_late_risk(order)}")
    print()
    check_matches_pipeline()
