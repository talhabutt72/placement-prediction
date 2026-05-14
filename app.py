# study_hours	attendance	sleep_hours	internet_usage	assignments_completed	previous_score	exam_score	placement_status

import streamlit as st
import joblib
import numpy as np

model = joblib.load("model.pkl")

st.title("Placement Prediction App")

# example inputs
study_hours = st.number_input("study_hours: ")
attendance = st.number_input("attendance: ")
sleep_hours = st.number_input("sleep_hours: ")
internet_usage = st.number_input("internet_usage: ")
assignments_completed = st.number_input("assignments_completed: ")
previous_score = st.number_input("previous_score: ")
exam_score = st.number_input("exam_score: ")




if st.button("Predict"):
    input_data = np.array([[study_hours, attendance, sleep_hours, internet_usage, assignments_completed, previous_score, exam_score]])

    prediction = model.predict(input_data)

    st.write("Prediction:", prediction[0])