
import streamlit as st
import pandas as pd
import joblib

model = joblib.load('rental_price_model.pkl')

model_columns = joblib.load('model_columns.pkl')

category_options = joblib.load('category_options.pkl')

st.title("German Rental Price Prediction")

st.write(
    "Enter the apartment details below to estimate its monthly rental price."
)

living_space = st.number_input(
    "Living Space (square metres)",
    min_value=10.0,
    max_value=500.0,
    value=70.0
)

number_rooms = st.number_input(
    "Number of Rooms",
    min_value=1.0,
    max_value=15.0,
    value=3.0
)

state = st.selectbox(
    "Select German State",
    category_options['regio1']
)

district = st.selectbox(
    "Select District",
    category_options['regio2']
)

if st.button("Predict Rental Price"):

    input_data = pd.DataFrame([{
        'livingSpace': living_space,
        'noRooms': number_rooms,
        'regio1': state,
        'regio2': district
    }])

    input_data = pd.get_dummies(input_data)

    input_data = input_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated Monthly Rent: €{prediction:,.2f}"
    )
