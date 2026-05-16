from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)


model    = joblib.load("artifacts/model/gradient_boosting_model.pkl")
scaler   = joblib.load("artifacts/processed/scaler.pkl")
FEATURES = joblib.load("artifacts/processed/feature_names.pkl")

print("\n Feature order expected by model:")
for i, f in enumerate(FEATURES):
    print(f"   [{i}] {repr(f)}")
print()


TREATMENT_ENCODING = {
    "Chemotherapy": 0,
    "Combination":  1,
    "Radiotherapy": 2,   
    "Surgery":      3,
}


@app.route("/")
def home():
    return render_template(
        "index.html",
        prediction=None,
        prob=None,
        css_class=None,
        treatment_options=list(TREATMENT_ENCODING.keys()),
        inputs={}
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        
        healthcare_costs   = float(request.form["healthcare_costs"])
        tumor_size_mm      = float(request.form["tumor_size"])
        mortality_rate     = float(request.form["mortality_rate"])
        treatment_type_str = request.form["treatment_type"]   
        diabetes_val       = int(request.form["diabetes"])    
        treatment_encoded = TREATMENT_ENCODING.get(treatment_type_str)
        if treatment_encoded is None:
            raise ValueError(
                f"Unknown Treatment_Type: '{treatment_type_str}'. "
                f"Valid options: {list(TREATMENT_ENCODING.keys())}"
            )

        # Capture inputs to persist state
        inputs = {
            "healthcare_costs": healthcare_costs,
            "tumor_size": tumor_size_mm,
            "mortality_rate": mortality_rate,
            "treatment_type": treatment_type_str,
            "diabetes": diabetes_val
        }

        input_df = pd.DataFrame([[
            healthcare_costs,
            tumor_size_mm,
            treatment_encoded,
            diabetes_val,
            mortality_rate,
        ]], columns=FEATURES)

        print("Input DataFrame:\n", input_df.to_string())

        scaled_input = scaler.transform(input_df)
        prediction   = model.predict(scaled_input)[0]     
        probability  = model.predict_proba(scaled_input)[0]

        print(f"Raw prediction: {repr(prediction)}, Proba: {probability}")

        if str(prediction).strip() == "Yes":
            result    = " Positive — Patient likely to survive 5 years"
            css_class = "low"
            prob_pct  = f"Survival probability: {probability[1]*100:.1f}%"
        else:
            result    = "Negative — Patient unlikely to survive 5 years"
            css_class = "high"
            prob_pct  = f"Non-survival probability: {probability[0]*100:.1f}%"

        return render_template(
            "index.html",
            prediction=result,
            prob=prob_pct,
            css_class=css_class,
            treatment_options=list(TREATMENT_ENCODING.keys()),
            inputs=inputs
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}",
            prob=None,
            css_class="err",
            treatment_options=list(TREATMENT_ENCODING.keys()),
            inputs=locals().get('inputs', {})
        )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)