import gradio as gr
import pandas as pd
import pickle
import numpy as np

# 1.Load Linear Regression Model
with open("student_lr_pipeline.pkl", "rb") as f:
    model = pickle.load(f)


# 2.Define Prediction Function
def predict_insurance(sex, smoker, region, age, bmi, children):
    input_df = pd.DataFrame([[
        age, sex, bmi, children, smoker, region
    ]], columns=[
        'age', 'sex', 'bmi', 'children', 'smoker', 'region'
    ])

    prediction = model.predict(input_df)[0]
    return f"Predicted Insurance Charges: {prediction:.2f} BDT"


# 3.Gradio App Interface
inputs = [
    gr.Radio(["Male", "Female"], label="Sex"),
    gr.Radio(["yes", "no"], label="Smoker"),
    gr.Dropdown(
        ["southwest", "southeast", "northwest", "northeast"],
        label="Region"
    ),
    gr.Number(label="Age", value=30),
    gr.Number(label="BMI", value=25.0),
    gr.Slider(0, 5, step=1, label="Number of Children")
]



app = gr.Interface(
    fn=predict_insurance,
    inputs=inputs,
    outputs="text",
    title="Insurance Charges Predictor",
    description="Predict insurance charges based on personal and demographic information."
)

app.launch(share=True)
