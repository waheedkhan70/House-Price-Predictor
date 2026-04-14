import os
import joblib 
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

MODEL_FILE = "model.pkl"
PIPELINE_FILE = 'pipeline.pkl'
DATA_FILE = "housing.csv"
INPUT_FILE = "input.csv"
OUTPUT_FILE = "output.csv"

def build_pipeline(num_attribs, cat_attribs):
    # For numerical columns
    num_pipline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # For categorical columns
    cat_pipline = Pipeline([ 
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Construct the full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipline, num_attribs), 
        ('cat', cat_pipline, cat_attribs)
    ])

    return full_pipeline


def train_and_save_model(data_path=DATA_FILE, model_path=MODEL_FILE, pipeline_path=PIPELINE_FILE):
    housing = pd.read_csv(data_path)

    housing['income_cat'] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(housing, housing['income_cat']):
        housing.loc[test_index].drop("income_cat", axis=1).to_csv(INPUT_FILE, index=False)
        housing = housing.loc[train_index].drop("income_cat", axis=1)

    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)

    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    joblib.dump(model, model_path)
    joblib.dump(pipeline, pipeline_path)
    return model, pipeline


def load_artifacts(model_path=MODEL_FILE, pipeline_path=PIPELINE_FILE):
    model = joblib.load(model_path)
    pipeline = joblib.load(pipeline_path)
    return model, pipeline


def predict_dataframe(input_df, model=None, pipeline=None):
    if model is None or pipeline is None:
        model, pipeline = load_artifacts()

    transformed_input = pipeline.transform(input_df)
    predictions = model.predict(transformed_input)
    output_df = input_df.copy()
    output_df['median_house_value'] = predictions
    return output_df


def run_cli_flow():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):
        train_and_save_model()
        print("Model is trained. Congrats!")
        return

    input_data = pd.read_csv(INPUT_FILE)
    output_df = predict_dataframe(input_data)
    output_df.to_csv(OUTPUT_FILE, index=False)
    print("Inference is complete, results saved to output.csv Enjoy!")

if __name__ == "__main__":
    run_cli_flow()