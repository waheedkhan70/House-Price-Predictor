🏠 House Price Prediction 

Web AppA machine learning web application that predicts house prices based on various input features. This project uses a Flask backend to serve a trained Scikit-Learn model.


📁 Project Structure

app.py: The main Flask application script that handles routing and prediction logic.
main.py: Likely the script used for data processing or initial model testing.
model.pkl / pipeline.pkl: Serialized machine learning model and preprocessing pipeline.
templates/: Contains index.html for the web interface.
static/: Contains styles.css for the frontend styling.
housing.csv: The dataset used for training/testing the model.
requirements.txt: List of Python dependencies.


🚀 Getting Started

1. Prerequisites
Ensure you have Python 3.x installed on your system.
2. Installation
Clone this repository and navigate to the project folder
:Bash
git clone <your-repo-link>
cd HOUSE-PRICE-PREDICTION
3. Install Dependencies
It is recommended to use a virtual environment
:Bash
# Create virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate

# Activate it (Mac/Linux)
source venv/bin/activate

# Install required packages
pip install -r requirements.txt

4. Run the Application
Start the Flask server by running
:Bash
python app.py
Once the server is running, open your browser and go to:http://127.0.0.1:5000


🛠️ Technologies Used

Python,Primary programming language
Flask,Web framework for the backend
Scikit-Learn,Machine learning library for the prediction model
Pandas/NumPy,Data manipulation and numerical operations
HTML/CSS,Frontend user interface
Pickle,Model serialization


📊 Model Details

The prediction is powered by a machine learning model stored in model.pkl. It utilizes a pipeline.pkl to ensure that input data from the web form is scaled and encoded exactly like the training data.


