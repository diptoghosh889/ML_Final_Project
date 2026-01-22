import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the model pipeline
with open("Insurance_lr_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# Define prediction function
def predict_charges(age, sex, bmi, children, smoker, region):
    sex_encoded = 1 if sex.lower() == "male" else 0
    smoker_encoded = 1 if smoker.lower() == "yes" else 0

    region_mapping = {
        "southwest": 2,
        "southeast": 3,
        "northwest": 1,
        "northeast": 0
    }
    region_encoded = region_mapping.get(region.lower(), 0)

    #input as DataFrame
    input_df = pd.DataFrame([[
        age, sex_encoded, bmi, children, smoker_encoded, region_encoded
    ]], columns=["age", "sex", "bmi", "children", "smoker", "region"])

    # Predict using pipeline
    prediction = model.predict(input_df)[0]

    # Format result
    return f"Predicted Insurance Charge: {prediction:,.2f}"

# Gradio Interface
inputs = [
    gr.Number(label="Age", value=30),
    gr.Radio(["male", "female"], label="Sex"),
    gr.Number(label="BMI", value=25.0),
    gr.Number(label="Children", value=0),
    gr.Radio(["yes", "no"], label="Smoker"),
    gr.Dropdown(["southwest", "southeast", "northwest", "northeast"], label="Region")
]

app = gr.Interface(
    fn=predict_charges,
    inputs=inputs,
    outputs="text",
    title="Insurance Charges Predictor",
    description="Predict insurance charges based on personal and lifestyle attributes."
)

# Launch app
app.launch(share=True)
