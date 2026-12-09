# Late-delivery warnings for Olist orders

Predict, at the moment an order is placed, whether it will be delivered after its
estimated delivery date, so the customer can be warned automatically. The project
compares logistic regression and gradient boosting with simple non-AI rules, and
summarises the results on a webpage for a manager (`website/index.html`).

Every number and chart on the webpage can be reproduced with the steps below.

## 1. Requirements

- Python 3.9 or newer (tested with Python 3.9.6 on macOS)
- About 400 MB of free disk space (data plus the virtual environment)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\pip` and `.venv\Scripts\python` instead of the
`.venv/bin/` paths below.

## 2. Download the data

The data is the **Brazilian E-Commerce Public Dataset by Olist**, published on Kaggle:

https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

It is not included in this repository because it is about 120 MB. To get it:

1. Sign in to Kaggle, open the link above and click **Download**.
2. Unzip the archive into a folder called `data` at the top of this project.

Or, with the [Kaggle command-line tool](https://github.com/Kaggle/kaggle-api) set up:

```bash
kaggle datasets download -d olistbr/brazilian-ecommerce -p data --unzip
```

The CSV files must sit directly inside `data/` (not in a subfolder):

```
data/
├── olist_customers_dataset.csv
├── olist_geolocation_dataset.csv
├── olist_order_items_dataset.csv
├── olist_order_payments_dataset.csv
├── olist_order_reviews_dataset.csv
├── olist_orders_dataset.csv
├── olist_products_dataset.csv
├── olist_sellers_dataset.csv
└── product_category_name_translation.csv
```

## 3. Reproduce the results

Run these from the project folder, in this order:

```bash
.venv/bin/python late_delivery.py     # ~10 s: models, baselines, all metrics
.venv/bin/python make_charts.py       # ~10 s: the two webpage charts
.venv/bin/python report_numbers.py    # ~10 s: prints every number on the webpage
.venv/bin/python predict.py           # ~30 s: trains the saved model, examples, consistency check
.venv/bin/python extra_checks.py      # ~10 s: results by region, learning curve, shared misses
```

Then copy the charts into the website:

```bash
cp outputs/charts/capacity_comparison.png outputs/charts/monthly_late_rate_promised_days.png website/assets/
```

All random steps use a fixed seed (42), so with the package versions in
`requirements.txt` the results are identical on every run. Other versions of
scikit-learn or pandas may change the last digits.

### What each step produces

| Script | Output | Contents |
|---|---|---|
| `late_delivery.py` | `outputs/results.csv` | Confusion matrix, precision, recall, F1, ROC-AUC and PR-AUC for each method, with thresholds tuned on validation |
| | `outputs/capacity_results.csv` | Same metrics when each method flags the riskiest 5%, 10% or 20% of orders, plus bootstrap intervals against the promised-window rule |
| `make_charts.py` | `outputs/charts/capacity_comparison.png` / `.svg` | Late orders caught at each warning rate, validation vs test |
| | `outputs/charts/monthly_late_rate_promised_days.png` / `.svg` | Monthly late rate and median promised delivery window |
| `report_numbers.py` | printed to screen | Every number quoted on the webpage, grouped by section |
| `predict.py` | `outputs/late_risk_model.pkl` | The trained logistic regression used by `predict_late_risk` |
| | printed to screen | Example predictions and a check against 200 real test orders |
| `extra_checks.py` | `outputs/region_results.csv` | Orders warned and late orders caught at 10%, by customer region and state, for the model and the promised-window rule |
| | `outputs/learning_curve.csv` | Results when training on 25%, 50% and 100% of the training orders (5 random subsets for 25% and 50%) |
| | `outputs/missed_late_orders.csv` | Late test orders, with which methods caught each one at 10% |

### Where each webpage number comes from

| Webpage section | Numbers | Reproduce with |
|---|---|---|
| Summary | ~7% late; monthly 1%–19%; 41% vs 21–26% at 10%; model vs random | `report_numbers.py` |
| 3. Data | 99,441 orders, 9 tables, Sep 2016 – Oct 2018; 96,201 orders kept | `report_numbers.py` |
| 4. Inputs and outputs | Example outputs (risk score 0.982, 15th percentile) | `predict.py` |
| 5. Model choice | 35% vs 24% (validation), 21% vs 26% (test) at 10% | `report_numbers.py` (or `outputs/capacity_results.csv`) |
| 6. Evaluation | Split sizes and late rates; 96% "never late" accuracy; 35%, 21%, ~11% | `report_numbers.py` |
| 7. Comparison | Capacity chart and table; 27 → 13 promised days; monthly chart | `make_charts.py`, `report_numbers.py` |
| 8. Limitations | "1 in 13" warned customers had a late order; bad-input handling; 200-order check | `report_numbers.py`, `predict.py` |
| 8. Limitations | Results by region (Northeast 60%, Southeast 14%, São Paulo 4%); learning curve (21%, 21%, 21%); 235 of 672 late orders missed by all methods | `extra_checks.py` |

## 4. Using the prediction function

```python
from predict import predict_late_risk

predict_late_risk({
    "purchase_timestamp": "2018-08-05 22:10",
    "estimated_delivery_date": "2018-08-11",
    "customer_state": "MA", "customer_zip_prefix": "65000",
    "payment_type": "boleto",
    "items": [{"price": 450.0, "freight_value": 95.0, "seller_state": "SP",
               "seller_zip_prefix": "13023", "category": "moveis_decoracao",
               "weight_g": 15000, "length_cm": 80, "height_cm": 50, "width_cm": 60}],
})
# {'ok': True, 'risk_score': 0.982, 'percentile': 100.0, 'risk_level': 'high', 'warnings': []}
```

The first call trains the model and saves it to `outputs/late_risk_model.pkl`
(needs the data folder). See the docstring of `predict_late_risk` for all input
fields and the output format. `risk_score` ranks orders but is not a calibrated
probability; use `percentile` or `risk_level` for decisions.

## 5. Project files

| File | Purpose |
|---|---|
| `late_delivery.py` | Builds the dataset from the raw CSVs (purchase-time features only), splits by time, runs baselines and models, writes the results |
| `make_charts.py` | Draws the two webpage charts |
| `report_numbers.py` | Prints every number quoted on the webpage |
| `predict.py` | `predict_late_risk()` for one new order, with input validation |
| `extra_checks.py` | Checks results by customer region and computes the learning curve |
| `website/` | The manager webpage (`index.html`) and its chart images |
| `outputs/` | Result tables and charts produced by the scripts |
| `requirements.txt` | Exact package versions used |

## 6. Method in brief

- **Label:** an order is late if it is delivered on a calendar day after its estimated delivery date.
- **Orders used:** delivered orders bought from January 2017 to August 2018, excluding orders whose estimated date is after the last delivery in the data.
- **Split by purchase date:** train Jan 2017 – Mar 2018, validation Apr – May 2018, test Jun – Aug 2018. Settings were chosen on validation; test was used once.
- **Inputs:** only information known at purchase (promised window, timing, distance, states, items, price, freight, product size, category, payment).
- **Comparison:** every method flags the same share of riskiest orders (5%, 10%, 20%), alongside random flagging and two rules: shortest promised window, and seller in a different state from the customer.

## Data licence

The Olist dataset is published on Kaggle under the CC BY-NC-SA 4.0 licence.
Credit: Olist, *Brazilian E-Commerce Public Dataset by Olist*, Kaggle.
