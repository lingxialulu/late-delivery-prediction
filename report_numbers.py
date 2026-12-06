"""Print every number quoted on the webpage, grouped by page section.

Run after late_delivery.py:  .venv/bin/python report_numbers.py
"""

from pathlib import Path

import pandas as pd

import late_delivery as L

OUT = Path(__file__).parent / "outputs"


def pct(x):
    """Format a fraction as a whole-number percentage.

    Args:
        x (float): Fraction, 0-1.

    Returns:
        str: E.g. ``"35%"``.
    """
    return f"{100 * x:.0f}%"


def main():
    """Print every number quoted on the webpage, by page section.

    Needs the ``data`` folder and ``outputs/capacity_results.csv``
    from late_delivery.py; rebuilds the dataset from the raw CSVs.

    Args:
        None.

    Returns:
        None. Prints to standard output.
    """
    raw = L.read("orders", parse_dates=["order_purchase_timestamp"])
    n_tables = len(list(L.DATA.glob("*.csv")))
    print("== Section 3: raw data")
    print(f"orders: {len(raw):,}; tables: {n_tables}; purchases "
          f"{raw['order_purchase_timestamp'].min():%b %Y} to {raw['order_purchase_timestamp'].max():%b %Y}")

    df = L.build_dataset()
    train, val, test = L.split(df)
    print("\n== Summary / sections 3 and 6: modelling dataset and split")
    print(f"orders kept: {len(df):,}; overall late rate {df['late'].mean():.1%}")
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        print(f"  {name:10s} {len(part):6,} orders, late rate {part['late'].mean():.1%}")
    print(f"'never late' accuracy on test: {1 - test['late'].mean():.1%}")

    month = df["order_purchase_timestamp"].dt.to_period("M")
    m = df.groupby(month).agg(late=("late", "mean"), promised=("promised_days", "median"))
    print("\n== Summary / section 7: monthly late rate and median promised days")
    print(f"monthly late rate ranges from {m['late'].min():.1%} ({m['late'].idxmin()}) "
          f"to {m['late'].max():.1%} ({m['late'].idxmax()})")
    print(m.assign(late=lambda d: (100 * d["late"]).round(1), promised=lambda d: d["promised"].round(1))
          .rename(columns={"late": "late %", "promised": "median promised days"}).to_string())

    cap = pd.read_csv(OUT / "capacity_results.csv")
    methods = {"Logistic regression (base)": "Logistic regression", "Gradient boosting (base)": "Gradient boosting",
               "Rule: short promised window": "Promised-window rule", "Random (reference)": "Random flagging"}
    print("\n== Sections 6 and 7: late orders caught (recall) at each warning rate")
    for share in L.CAPACITIES:
        print(f"-- flagging {pct(share)} of orders")
        for key, label in methods.items():
            cells = []
            for split in ["val", "test"]:
                r = cap[(cap["share"] == share) & (cap["method"] == key) & (cap["split"] == split)].iloc[0]
                cells.append(f"{split}: {r.TP} of {r.TP + r.FN} ({pct(r.recall)}), "
                             f"precision {r.precision:.3f}, lift {r.lift:.1f}x")
            print(f"  {label:22s} " + " | ".join(cells))

    lr_test = cap[(cap["share"] == 0.10) & (cap["method"] == "Logistic regression (base)")
                  & (cap["split"] == "test")].iloc[0]
    print(f"\n== Section 8: at 10% on test, 1 in {1 / lr_test.precision:.0f} warned customers had a late order")
    print("\nPrediction examples and the 200-order check: run predict.py")


if __name__ == "__main__":
    main()
