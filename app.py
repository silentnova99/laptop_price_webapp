import pickle

import pandas as pd
from flask import Flask, render_template, request

from feature_utils import prepare_features

app = Flask(__name__)
MODEL_PATH = "model.pkl"


with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

CURRENCY_SYMBOLS = {"EUR": "€", "INR": "₹"}
CONVERSION_EUR_TO_INR = 90.0  # Updated 2026 exchange approximation
PRICE_RANGE_DELTA = 0.10

FORM_OPTIONS = {
    "companies": [
        "Dell",
        "Lenovo",
        "HP",
        "Asus",
        "Acer",
        "MSI",
        "Toshiba",
        "Apple",
        "Samsung",
        "Razer",
        "Microsoft",
        "Xiaomi",
        "Chuwi",
    ],
    "types": [
        "Notebook",
        "Gaming",
        "Ultrabook",
        "2 in 1 Convertible",
        "Workstation",
        "Netbook",
    ],
    "cpu_families": [
        "Intel Core i3",
        "Intel Core i5",
        "Intel Core i7",
        "Intel Core i9",
        "AMD Ryzen",
        "Intel Celeron",
        "Intel Pentium",
        "Intel Atom",
        "Intel Core M",
        "Other",
    ],
    "gpu_tiers": [
        "Intel Integrated",
        "AMD Integrated",
        "Nvidia MX",
        "Nvidia GTX",
        "Nvidia RTX",
        "Nvidia Quadro",
        "AMD Radeon",
        "Other",
    ],
    "storage_types": [
        "SSD",
        "HDD",
        "Other",
    ],
}


def safe_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


@app.route("/", methods=["GET", "POST"])
def index():
    predicted_price_eur = None
    predicted_price_inr = None
    currency = "EUR"
    predicted_price = None

    if request.method == "POST":
        form = request.form
        currency = form.get("Currency", "EUR")

        sample = {
            "Company": form.get("Company", ""),
            "TypeName": form.get("TypeName", ""),
            "Cpu": form.get("CpuFamily", ""),
            "Gpu": form.get("GpuTier", ""),
            "StorageType": form.get("StorageType", ""),
            "Ram": safe_float(form.get("Ram", "")),
            "Memory": safe_float(form.get("Memory", "")),
            "Weight": safe_float(form.get("Weight", "")),
        }

        input_df = prepare_features(pd.DataFrame([sample]))
        predicted_price_eur = model.predict(input_df)[0]
        predicted_price_inr = predicted_price_eur * CONVERSION_EUR_TO_INR

        predicted_price = predicted_price_inr if currency == "INR" else predicted_price_eur
        delta = predicted_price * PRICE_RANGE_DELTA
        price_min = max(predicted_price - delta, 0)
        price_max = predicted_price + delta
    else:
        price_min = price_max = None

    return render_template(
        "index.html",
        predicted_price=predicted_price,
        predicted_price_eur=predicted_price_eur,
        predicted_price_inr=predicted_price_inr,
        price_min=price_min,
        price_max=price_max,
        currency=currency,
        currency_symbol=CURRENCY_SYMBOLS.get(currency, "€"),
        conversion_rate=CONVERSION_EUR_TO_INR,
        options=FORM_OPTIONS,
    )

    return render_template(
        "index.html",
        predicted_price=predicted_price,
        predicted_price_eur=predicted_price_eur,
        predicted_price_inr=predicted_price_inr,
        currency=currency,
        currency_symbol=CURRENCY_SYMBOLS.get(currency, "€"),
        conversion_rate=CONVERSION_EUR_TO_INR,
        options=FORM_OPTIONS,
    )


if __name__ == "__main__":
    # http://127.0.0.1:5000
    app.run(debug=True)

