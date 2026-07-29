# ==========================================================
# CONCRETE COMPRESSIVE STRENGTH PREDICTION APP
# ==========================================================

import streamlit as st
import pandas as pd
import pickle

from tensorflow.keras.models import load_model

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Concrete Strength Prediction",
    page_icon="🏗️",
    layout="wide"
)

# ==========================================================
# LOAD MODEL
# ==========================================================

model = load_model("concrete_model.keras")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ==========================================================
# TITLE
# ==========================================================

st.title("🏗️ Concrete Compressive Strength Prediction System")

st.markdown(
"""
This system predicts the **compressive strength of concrete (MPa)**
using an Artificial Neural Network.

Enter the concrete mix proportions below.
"""
)

# ==========================================================
# INPUTS
# ==========================================================

col1, col2 = st.columns(2)

with col1:

    cement = st.number_input(
        "Cement (kg/m³)",
        min_value=0.0,
        value=540.0
    )

    slag = st.number_input(
        "Blast Furnace Slag (kg/m³)",
        min_value=0.0,
        value=0.0
    )

    flyash = st.number_input(
        "Fly Ash (kg/m³)",
        min_value=0.0,
        value=0.0
    )

    water = st.number_input(
        "Water (kg/m³)",
        min_value=0.0,
        value=162.0
    )

with col2:

    superplasticizer = st.number_input(
        "Superplasticizer (kg/m³)",
        min_value=0.0,
        value=2.5
    )

    coarse = st.number_input(
        "Coarse Aggregate (kg/m³)",
        min_value=0.0,
        value=1040.0
    )

    fine = st.number_input(
        "Fine Aggregate (kg/m³)",
        min_value=0.0,
        value=676.0
    )

    age = st.number_input(
        "Age (Days)",
        min_value=1,
        value=28
    )

# ==========================================================
# PREDICT BUTTON
# ==========================================================

if st.button("Predict Concrete Strength"):

    input_data = pd.DataFrame(
        [[
            cement,
            slag,
            flyash,
            water,
            superplasticizer,
            coarse,
            fine,
            age
        ]],
        columns=[
            "Cement (component 1)(kg in a m^3 mixture)",
            "Blast Furnace Slag (component 2)(kg in a m^3 mixture)",
            "Fly Ash (component 3)(kg in a m^3 mixture)",
            "Water  (component 4)(kg in a m^3 mixture)",
            "Superplasticizer (component 5)(kg in a m^3 mixture)",
            "Coarse Aggregate  (component 6)(kg in a m^3 mixture)",
            "Fine Aggregate (component 7)(kg in a m^3 mixture)",
            "Age (day)"
        ]
    )

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    strength = float(prediction[0][0])

    st.success(f"Predicted Compressive Strength: {strength:.2f} MPa")

    # ======================================================
    # CONCRETE GRADE
    # ======================================================

    if strength < 20:
        grade = "Below C20"
        colour = "🔴"

    elif strength < 25:
        grade = "C20"

        colour = "🟠"

    elif strength < 30:
        grade = "C25"

        colour = "🟡"

    elif strength < 35:
        grade = "C30"

        colour = "🟢"

    elif strength < 40:
        grade = "C35"

        colour = "🟢"

    elif strength < 50:
        grade = "C40"

        colour = "🔵"

    else:
        grade = "High Strength Concrete"

        colour = "🟣"

    st.subheader("Concrete Grade")

    st.write(f"{colour} **{grade}**")

    # ======================================================
    # ENGINEERING COMMENT
    # ======================================================

    st.subheader("Engineering Recommendation")

    if strength < 20:

        st.error(
            "Concrete strength is low. "
            "Not recommended for reinforced structural members."
        )

    elif strength < 30:

        st.warning(
            "Suitable for light structural works "
            "such as slabs and residential buildings."
        )

    elif strength < 40:

        st.success(
            "Suitable for reinforced concrete beams, columns and slabs."
        )

    else:

        st.success(
            "Suitable for high-strength structural applications."
        )

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.write("Developed using TensorFlow + Streamlit")