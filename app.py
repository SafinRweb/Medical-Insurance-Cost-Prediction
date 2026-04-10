import gradio as gr
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('insurance_model.pkl')

def predict_charges(age, sex, bmi, children, smoker, region):
    # Recreate the engineered feature
    is_obese = 1 if bmi >= 30 else 0
    
    # Create a DataFrame for the input
    input_data = pd.DataFrame({
        'age': [age],
        'sex': [sex],
        'bmi': [bmi],
        'children': [children],
        'smoker': [smoker],
        'region': [region],
        'is_obese': [is_obese]
    })
    
    # Predict using the loaded pipeline
    prediction = model.predict(input_data)[0]
    return f"Estimated Insurance Charges: ${prediction:.2f}"

# Define the Gradio interface
interface = gr.Interface(
    fn=predict_charges,
    inputs=[
        gr.Slider(18, 100, step=1, label="Age"),
        gr.Radio(["male", "female"], label="Sex"),
        gr.Slider(10.0, 50.0, step=0.1, label="BMI"),
        gr.Slider(0, 10, step=1, label="Number of Children"),
        gr.Radio(["yes", "no"], label="Smoker"),
        gr.Dropdown(["southwest", "southeast", "northwest", "northeast"], label="Region")
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Health Insurance Cost Predictor",
    description="Enter patient details to estimate medical insurance charges.",
    flagging_mode="never"
)

# Launch the app
interface.launch()