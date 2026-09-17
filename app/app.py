import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page title and icon
st.set_page_config(page_title="Dự đoán Bệnh Đột Quỵ", page_icon="⚕️")

st.title("⚕️ Ứng dụng Dự đoán Bệnh Đột Quỵ")
st.write("Ứng dụng này sử dụng Machine Learning để dự đoán khả năng mắc bệnh đột quỵ dựa trên các chỉ số sức khỏe.")

# Create form for user input
st.header("Nhập thông tin bệnh nhân")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Tuổi", min_value=0, max_value=120, value=50)
    hypertension = st.selectbox("Có bệnh cao huyết áp không?", options=[0, 1], format_func=lambda x: "Có" if x == 1 else "Không")
    heart_disease = st.selectbox("Có bệnh tim không?", options=[0, 1], format_func=lambda x: "Có" if x == 1 else "Không")

with col2:
    avg_glucose_level = st.number_input("Mức đường huyết trung bình", value=100.0)
    bmi = st.number_input("Chỉ số BMI", value=25.0)
    smoking_status = st.selectbox("Tình trạng hút thuốc", options=["never smoked", "formerly smoked", "smokes", "Unknown"])

if st.button("Dự đoán", type="primary"):
    # TODO: Load mô hình đã lưu
    # model_path = os.path.join("models", "best_stroke_model.pkl")
    # if os.path.exists(model_path):
    #     model = joblib.load(model_path)
    #     # input_data = pd.DataFrame({...})
    #     # prediction = model.predict(input_data)
    #     
    #     st.success("Kết quả: ...")
    # else:
    #     st.warning("Chưa tìm thấy file mô hình. Vui lòng huấn luyện và lưu mô hình vào thư mục 'models/'.")
    
    st.info("Tính năng dự đoán đang chờ kết nối với mô hình Machine Learning!")
