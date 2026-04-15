import streamlit as st
import joblib
import numpy as np

scaler=joblib.load("scaler.pkl")
model=joblib.load("model.pkl")


st.title("Churn Prediction App")
st.divider()
st.write("please enter the values and hit the predict button for getting a prediction")
st.divider()
age=st.number_input("enter age",min_value=10,max_value=100, value=30)

tenure=st.number_input("enter tenure", min_value=0,max_value=130, value=10)
monthlycharge=st.number_input("enter monthly charge", min_value=30,max_value=150)
gender=st.selectbox("enter the gender",["male","female"])
st.divider()
predictbutton=st.button("Predict")
st.divider()
if predictbutton:
  gender_selected=1 if gender=="female" else 0
  X=[age,gender_selected,tenure,monthlycharge]
  X1=np.array(X)
  X_array=scaler.transform([X])
  prediction=model.predict(X_array)[0]
  predicted="yes churn" if prediction==1 else "not churn"
  st.balloons()

  st.write({f"predicted:{predicted}"})
else:
  st.write("please enter the values and use predict button")