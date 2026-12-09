"""Region, learning-curve and shared-miss checks for the models.

Run after late_delivery.py:  .venv/bin/python extra_checks.py
"""

import numpy as np
import pandas as pd

import late_delivery as L

SHARE = 0.10
SEEDS = [42, 43, 44, 45, 46]
FRACTIONS = [0.25, 0.50, 1.00]

# Brazil's five official macro-regions.
REGION = {
    **dict.fromkeys(["AC", "AM", "AP", "PA", "RO", "RR", "TO"], "North"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Northeast"),
    **dict.fromkeys(["DF", "GO", "MS", "MT"], "Centre-West"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Southeast"),
    **dict.fromkeys(["PR", "RS", "SC"], "South"),
}


def group_table(part, flags, by):
    """Summarise flagged orders and late orders caught per group.

    Args:
        part (pandas.DataFrame): One split, with ``late`` and ``by``.
        flags (numpy.ndarray): 0/1 flags, one per row of ``part``.
        by (str): Grouping column, e.g. ``"region"``.

    Returns:
        pandas.DataFrame: Indexed by group, largest first, with counts
            ``orders``, ``late``, ``flagged``, ``caught`` and rates
            ``late_rate``, ``share_flagged``, ``recall``,
            ``precision`` (NaN when no order is flagged or late).
    """
    d = part.assign(flag=flags)
    d["hit"] = d["flag"] * d["late"]
    g = d.groupby(by).agg(orders=("late", "size"), late=("late", "sum"),
                          flagged=("flag", "sum"), caught=("hit", "sum"))
    g["late_rate"] = g["late"] / g["orders"]
    g["share_flagged"] = g["flagged"] / g["orders"]
    g["recall"] = g["caught"] / g["late"]
    g["precision"] = g["caught"] / g["flagged"].replace(0, np.nan)
    return g.sort_values("orders", ascending=False)


def main():
    """Print region results, learning curve and shared misses at 10%.

    Needs the ``data`` folder. Writes ``outputs/region_results.csv``,
    ``outputs/learning_curve.csv`` and
    ``outputs/missed_late_orders.csv``.

    Args:
        None.

    Returns:
        None. Prints the tables and writes the three CSV files.
    """
    df = L.build_dataset()
    df["region"] = df["customer_state"].map(REGION)
    train, val, test = L.split(df)
    numeric = L.FEATURE_SETS["base"]
    cols = numeric + L.CATEGORICAL
    pd.set_option("display.width", 200)

    # 1. Does it work for everyone? One global top-10% cut, then per group.
    model = L.make_models(numeric)["Logistic regression"].fit(train[cols], train["late"])
    tables = []
    for split_name, part in [("val", val), ("test", test)]:
        lr_flags = L.flag_top(model.predict_proba(part[cols])[:, 1], SHARE)
        rule_flags = L.flag_top(-part["promised_days"].to_numpy(), SHARE)
        for method, flags in [("Logistic regression", lr_flags), ("Promised-window rule", rule_flags)]:
            for by in ["region", "customer_state"]:
                t = group_table(part, flags, by).reset_index().rename(columns={by: "group"})
                tables.append(t.assign(split=split_name, method=method, level=by))
    regions = pd.concat(tables, ignore_index=True)
    regions.to_csv(L.OUT / "region_results.csv", index=False)

    fmt = {"late_rate": "{:.1%}".format, "share_flagged": "{:.1%}".format,
           "recall": "{:.0%}".format, "precision": "{:.0%}".format}
    show = ["group", "orders", "late", "late_rate", "share_flagged", "caught", "recall", "precision"]
    for split_name in ["val", "test"]:
        for method in ["Logistic regression", "Promised-window rule"]:
            r = regions[(regions.split == split_name) & (regions.method == method)]
            print(f"\n== {method}, {split_name}, flagging {SHARE:.0%} of all orders: by region")
            print(r[r.level == "region"][show].to_string(index=False, formatters=fmt))
            s = r[(r.level == "customer_state") & (r.late >= 20)]
            print(f"   states with >= 20 late orders ({len(s)}): recall from "
                  f"{s.recall.min():.0%} ({s.loc[s.recall.idxmin(), 'group']}) to "
                  f"{s.recall.max():.0%} ({s.loc[s.recall.idxmax(), 'group']})")

    # 2. Learning curve: random subsets of the training period, 5 seeds each.
    rows = []
    for frac in FRACTIONS:
        for seed in (SEEDS if frac < 1 else SEEDS[:1]):
            sub = train.sample(frac=frac, random_state=seed) if frac < 1 else train
            for name, m in L.make_models(numeric).items():
                m.fit(sub[cols], sub["late"])
                for split_name, part in [("val", val), ("test", test)]:
                    score = m.predict_proba(part[cols])[:, 1]
                    flags = L.flag_top(score, SHARE)
                    met = L.metrics(part["late"], flags, score)
                    rows.append({"fraction": frac, "seed": seed, "n_train": len(sub), "model": name,
                                 "split": split_name, "recall_at_10": met["recall"],
                                 "precision_at_10": met["precision"], "pr_auc": met["PR_AUC"],
                                 "roc_auc": met["ROC_AUC"]})
    lc = pd.DataFrame(rows)
    lc.to_csv(L.OUT / "learning_curve.csv", index=False)
    summary = (lc.groupby(["model", "split", "fraction"])
                 .agg(n_train=("n_train", "first"), recall_at_10=("recall_at_10", "mean"),
                      recall_min=("recall_at_10", "min"), recall_max=("recall_at_10", "max"),
                      roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean")).round(3))
    print("\n== Learning curve (mean of 5 random subsets for 25% and 50%)")
    print(summary.to_string())

    # 3. Late test orders missed by all three methods at 10%.
    print("\n== Late test orders missed by every method at 10%")
    flags = {"lr": L.flag_top(model.predict_proba(test[cols])[:, 1], SHARE),
             "rule": L.flag_top(-test["promised_days"].to_numpy(), SHARE)}
    gb = L.make_models(numeric)["Gradient boosting"].fit(train[cols], train["late"])
    flags["gb"] = L.flag_top(gb.predict_proba(test[cols])[:, 1], SHARE)
    late = test[test["late"] == 1].assign(**{k: v[test["late"].to_numpy() == 1] for k, v in flags.items()})
    late["n_caught_by"] = late[["lr", "gb", "rule"]].sum(axis=1)
    late["group"] = np.where(late["n_caught_by"] == 0, "missed by all", "caught by at least one")
    n_miss = (late["n_caught_by"] == 0).sum()
    print(f"late orders: {len(late)}; missed by all: {n_miss} ({n_miss / len(late):.0%}); "
          f"caught by all three: {(late['n_caught_by'] == 3).sum()}")
    for k in ["lr", "gb", "rule"]:
        missed_k = late[k] == 0
        print(f"  {k:4s} misses {missed_k.sum()}; of these, also missed by both others: "
              f"{(missed_k & (late['n_caught_by'] == 0)).sum() / missed_k.sum():.0%}")
    late["month"] = late["order_purchase_timestamp"].dt.to_period("M").astype(str)
    late.to_csv(L.OUT / "missed_late_orders.csv", index=False)
    test_all = test.assign(group="all test orders",
                           month=test["order_purchase_timestamp"].dt.to_period("M").astype(str))
    both = pd.concat([late, test_all])
    print("\nshare by month (columns sum to 100%):")
    print(pd.crosstab(both["month"], both["group"], normalize="columns").map("{:.0%}".format).to_string())
    print("\nshare by region:")
    print(pd.crosstab(both["region"], both["group"], normalize="columns").map("{:.0%}".format).to_string())
    print("\nmedians:")
    print(both.groupby("group")[["promised_days", "max_distance_km", "total_price"]].median().round(1).to_string())
    print("\ncross-state share:")
    print(both.groupby("group")["cross_state"].mean().map("{:.0%}".format).to_string())


if __name__ == "__main__":
    main()
