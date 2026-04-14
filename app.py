import io
import os

import pandas as pd
from flask import Flask, Response, render_template, request

from main import MODEL_FILE, PIPELINE_FILE, load_artifacts, predict_dataframe, train_and_save_model

app = Flask(__name__)

FEATURE_COLUMNS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity",
]

OCEAN_OPTIONS = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


def get_model_and_pipeline():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):
        train_and_save_model()
    return load_artifacts()


MODEL, PIPELINE = get_model_and_pipeline()


@app.get("/")
def home():
    return render_template("index.html", ocean_options=OCEAN_OPTIONS)


@app.post("/predict")
def predict_single():
    try:
        input_row = pd.DataFrame(
            [
                {
                    "longitude": float(request.form["longitude"]),
                    "latitude": float(request.form["latitude"]),
                    "housing_median_age": float(request.form["housing_median_age"]),
                    "total_rooms": float(request.form["total_rooms"]),
                    "total_bedrooms": float(request.form["total_bedrooms"]),
                    "population": float(request.form["population"]),
                    "households": float(request.form["households"]),
                    "median_income": float(request.form["median_income"]),
                    "ocean_proximity": request.form["ocean_proximity"],
                }
            ]
        )

        result_df = predict_dataframe(
            input_row[FEATURE_COLUMNS],
            model=MODEL,
            pipeline=PIPELINE,
        )
        prediction = float(result_df.loc[0, "median_house_value"])
        return render_template(
            "index.html",
            ocean_options=OCEAN_OPTIONS,
            prediction=f"₹{prediction:,.2f}",
        )
    except (ValueError, KeyError):
        return render_template(
            "index.html",
            ocean_options=OCEAN_OPTIONS,
            error="Invalid input. Please check the form values and try again.",
        )


@app.post("/predict-batch")
def predict_batch():
    file = request.files.get("csv_file")
    if not file or file.filename == "":
        return render_template(
            "index.html",
            ocean_options=OCEAN_OPTIONS,
            error="Please upload a CSV file.",
        )

    try:
        batch_df = pd.read_csv(file)
        missing = [col for col in FEATURE_COLUMNS if col not in batch_df.columns]
        if missing:
            return render_template(
                "index.html",
                ocean_options=OCEAN_OPTIONS,
                error=f"Missing required columns: {', '.join(missing)}",
            )

        result_df = predict_dataframe(
            batch_df[FEATURE_COLUMNS],
            model=MODEL,
            pipeline=PIPELINE,
        )

        csv_buffer = io.StringIO()
        result_df.to_csv(csv_buffer, index=False)
        csv_buffer.seek(0)

        return Response(
            csv_buffer.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=house_price_predictions.csv"},
        )
    except Exception:
        return render_template(
            "index.html",
            ocean_options=OCEAN_OPTIONS,
            error="Unable to process the uploaded file. Please use a valid CSV.",
        )


if __name__ == "__main__":
    app.run(debug=True)
