import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# CẤU HÌNH VÀ TẢI MÔ HÌNH
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
FIGURE_DIR = BASE_DIR / "figures"

st.set_page_config(
    page_title="Stroke Prediction | Hỗ trợ sàng lọc",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_artifacts():
    classifier = joblib.load(MODEL_DIR / "best_stroke_model.joblib")
    clustering = joblib.load(MODEL_DIR / "kmeans_clustering.joblib")
    return classifier, clustering

try:
    classifier_artifact, clustering_artifact = load_artifacts()
except Exception as exc:
    st.error("Không thể tải mô hình. Hãy kiểm tra thư mục models và cài đúng requirements.txt.")
    st.exception(exc)
    st.stop()

# ---------------------------------------------------------
# TIỀN XỬ LÝ ĐẦU VÀO THEO NOTEBOOK 03
# ---------------------------------------------------------
FEATURES = classifier_artifact["feature_names"]
THRESHOLD = classifier_artifact.get("threshold", 0.5)
BMI_LOWER = classifier_artifact["bmi_lower"]
BMI_UPPER = classifier_artifact["bmi_upper"]
SCALER = classifier_artifact["scaler"]
SCALE_COLUMNS = classifier_artifact["scale_columns"]
MODEL = classifier_artifact["model"]

def make_feature_row(values):
    """Mã hóa dữ liệu đầu vào theo đúng các cột đã dùng khi huấn luyện."""
    row = {
        "age": float(values["age"]),
        "hypertension": int(values["hypertension"]),
        "heart_disease": int(values["heart_disease"]),
        "avg_glucose_level": float(values["avg_glucose_level"]),
        "bmi": float(np.clip(values["bmi"], BMI_LOWER, BMI_UPPER)),
        "gender_Male": int(values["gender"] == "Male"),
        "ever_married_Yes": int(values["ever_married"] == "Yes"),
        "work_type_Never_worked": int(values["work_type"] == "Never_worked"),
        "work_type_Private": int(values["work_type"] == "Private"),
        "work_type_Self-employed": int(values["work_type"] == "Self-employed"),
        "work_type_children": int(values["work_type"] == "children"),
        "Residence_type_Urban": int(values["Residence_type"] == "Urban"),
        "smoking_status_formerly smoked": int(values["smoking_status"] == "formerly smoked"),
        "smoking_status_never smoked": int(values["smoking_status"] == "never smoked"),
        "smoking_status_smokes": int(values["smoking_status"] == "smokes"),
    }
    frame = pd.DataFrame([row])
    frame = frame.reindex(columns=FEATURES, fill_value=0)

    # Notebook 03 chỉ chuẩn hóa age, avg_glucose_level và bmi.
    frame[SCALE_COLUMNS] = SCALER.transform(frame[SCALE_COLUMNS])
    return frame

def make_clustering_row(values):
    """Chuẩn bị đặc trưng dạng chưa chuẩn hóa theo dữ liệu clean của Notebook 05."""
    row = {
        "age": float(values["age"]),
        "hypertension": int(values["hypertension"]),
        "heart_disease": int(values["heart_disease"]),
        "avg_glucose_level": float(values["avg_glucose_level"]),
        "bmi": float(np.clip(values["bmi"], BMI_LOWER, BMI_UPPER)),
        "gender_Male": int(values["gender"] == "Male"),
        "ever_married_Yes": int(values["ever_married"] == "Yes"),
        "work_type_Never_worked": int(values["work_type"] == "Never_worked"),
        "work_type_Private": int(values["work_type"] == "Private"),
        "work_type_Self-employed": int(values["work_type"] == "Self-employed"),
        "work_type_children": int(values["work_type"] == "children"),
        "Residence_type_Urban": int(values["Residence_type"] == "Urban"),
        "smoking_status_formerly smoked": int(values["smoking_status"] == "formerly smoked"),
        "smoking_status_never smoked": int(values["smoking_status"] == "never smoked"),
        "smoking_status_smokes": int(values["smoking_status"] == "smokes"),
    }
    columns = clustering_artifact["feature_columns"]
    frame = pd.DataFrame([row]).reindex(columns=columns, fill_value=0)
    return frame

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.title("🧠 Stroke Prediction")
    st.caption("Ứng dụng minh họa học máy")
    page = st.radio(
        "Điều hướng",
        ["Tổng quan", "Dự đoán nguy cơ", "Phân tích gom cụm", "Đánh giá mô hình"],
    )
    st.divider()

    # Điều chỉnh ngưỡng phân loại linh hoạt cho bài toán y tế
    if page == "Dự đoán nguy cơ":
        st.subheader("⚙️ Cấu hình ngưỡng cảnh báo")
        current_threshold_pct = st.slider(
            "Ngưỡng phân loại (Threshold)",
            min_value=20,
            max_value=80,
            value=int(round(float(THRESHOLD) * 100)),
            step=5,
            format="%d%%",
            help="Hạ ngưỡng (ví dụ 35%) để tăng độ nhạy (Recall) trong khám sàng lọc; nâng ngưỡng (ví dụ 65%) để giảm báo động giả.",
        )
        current_threshold = current_threshold_pct / 100.0
        if current_threshold < 0.45:
            st.caption("🟢 Chế độ: **Sàng lọc sớm** (Ưu tiên phát hiện tối đa ca bệnh)")
        elif current_threshold <= 0.55:
            st.caption("🟡 Chế độ: **Tiêu chuẩn cân bằng** (Mặc định)")
        else:
            st.caption("🔴 Chế độ: **Khắt khe** (Chỉ cảnh báo khi nguy cơ rất cao)")
        st.divider()
    else:
        current_threshold = THRESHOLD

    st.caption("Đề tài: Phân tích và Dự đoán Bệnh Đột Quỵ")
    st.caption("Mô hình phân lớp: Logistic Regression")
    st.caption("Thuật toán gom cụm: K-Means (K = 3)")

# ---------------------------------------------------------
# TRANG TỔNG QUAN
# ---------------------------------------------------------
if page == "Tổng quan":
    st.title("🧠 Phân tích và Dự đoán nguy cơ đột quỵ")
    st.markdown(
        "Ứng dụng minh họa quy trình học máy của nhóm: tiền xử lý dữ liệu, "
        "phân lớp dự đoán và gom cụm bệnh nhân."
    )
    st.warning(
        "Lưu ý: Đây là sản phẩm học tập/minh họa, không phải công cụ chẩn đoán y khoa. "
        "Kết quả không thay thế thăm khám, xét nghiệm hoặc tư vấn của bác sĩ."
    )

    m = classifier_artifact["test_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mô hình phân lớp", "Logistic Regression")
    c2.metric("Recall trên Test", f'{m["Recall"]:.0%}')
    c3.metric("ROC-AUC trên Test", f'{m["ROC-AUC"]:.4f}')
    c4.metric("Số cụm K-Means", "3")

    st.subheader("Quy trình thực hiện")
    steps = pd.DataFrame({
        "Giai đoạn": ["EDA", "Tiền xử lý", "Phân lớp", "Gom cụm", "Ứng dụng"],
        "Nội dung": [
            "Khám phá và trực quan hóa dữ liệu",
            "Xử lý BMI thiếu, mã hóa biến phân loại, chuẩn hóa và SMOTE",
            "So sánh 4 thuật toán, lựa chọn Logistic Regression theo Recall",
            "K-Means với K = 3 và phân tích đặc trưng từng cụm",
            "Nhập thông tin minh họa, xem dự đoán và cụm tương ứng",
        ],
    })
    st.dataframe(steps, use_container_width=True, hide_index=True)

    st.subheader("Một số biểu đồ trong báo cáo")
    for filename, caption in [
        ("01_numerical_distributions.png", "Phân phối các đặc trưng số"),
        ("14_correlation_matrix.png", "Ma trận tương quan"),
        ("18_cluster_distribution.png", "Phân bố bệnh nhân theo cụm"),
    ]:
        path = FIGURE_DIR / filename
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)

# ---------------------------------------------------------
# TRANG DỰ ĐOÁN
# ---------------------------------------------------------
elif page == "Dự đoán nguy cơ":
    st.title("🩺 Nhập thông tin và dự đoán")
    st.write(
        "Nhập các thông tin dưới đây. Mô hình Logistic Regression sẽ trả về "
        "nhãn dự đoán và xác suất ước tính theo mô hình đã huấn luyện."
    )
    st.info(
        "Các trường nhập liệu tương ứng với những đặc trưng có trong bộ dữ liệu của nhóm. "
        "Giá trị BMI được giới hạn theo bước xử lý ngoại lai của Notebook 03."
    )

    with st.form("patient_form"):
        st.subheader("Thông tin cá nhân và sức khỏe")
        col1, col2, col3 = st.columns(3)

        # Giá trị hiển thị hoàn toàn bằng tiếng Việt; trước khi đưa vào mô hình,
        # các lựa chọn được ánh xạ về đúng nhãn gốc đã dùng khi huấn luyện.
        with col1:
            age_text = st.text_input(
                "Tuổi",
                placeholder="Nhập tuổi, ví dụ: 47",
                help="Nhập tuổi theo năm. Có thể nhập số thập phân nếu dữ liệu có phần lẻ.",
            )
            gender_label = st.selectbox("Giới tính", ["Nữ", "Nam"])
            married_label = st.selectbox(
                "Tình trạng hôn nhân",
                ["Chưa từng kết hôn", "Đã từng kết hôn"],
                help="Trường này có trong bộ dữ liệu huấn luyện và được mô hình sử dụng, vì vậy cần giữ lại.",
            )
            hypertension_label = st.selectbox("Có bị cao huyết áp không?", ["Không", "Có"])

        with col2:
            heart_disease_label = st.selectbox("Có bệnh tim không?", ["Không", "Có"])
            work_label = st.selectbox(
                "Loại công việc",
                ["Tư nhân", "Tự kinh doanh", "Cơ quan nhà nước", "Trẻ em", "Chưa từng làm việc"],
            )
            residence_label = st.selectbox("Khu vực sinh sống", ["Nông thôn", "Thành thị"])
            smoking_label = st.selectbox(
                "Tình trạng hút thuốc",
                ["Không rõ", "Chưa từng hút", "Đã từng hút", "Đang hút"],
            )

        with col3:
            bmi_text = st.text_input(
                "Chỉ số BMI",
                placeholder="Nhập BMI, ví dụ: 25.1",
                help="BMI = cân nặng (kg) / [chiều cao (m)]². Ví dụ: 25.1. Giá trị được xử lý theo giới hạn ngoại lai trong Notebook 03.",
            )
            glucose_text = st.text_input(
                "Mức đường huyết trung bình",
                placeholder="Nhập mức đường huyết, ví dụ: 98.6",
                help="Nhập giá trị avg_glucose_level trong dữ liệu. Ví dụ: 98.6. Không tự đổi đơn vị.",
            )
            st.info("Hãy nhập số vào 3 ô Tuổi, BMI và Mức đường huyết. Các mục còn lại chọn phương án phù hợp.")

        submitted = st.form_submit_button("Phân tích thông tin", type="primary", use_container_width=True)

    if submitted:
        try:
            age = float(age_text.strip().replace(",", "."))
            bmi = float(bmi_text.strip().replace(",", "."))
            avg_glucose_level = float(glucose_text.strip().replace(",", "."))
        except (ValueError, AttributeError):
            st.error("Vui lòng nhập đầy đủ Tuổi, BMI và Mức đường huyết bằng số. Ví dụ: 47, 25.1 và 98.6.")
            st.stop()

        if not 0 <= age <= 120:
            st.error("Tuổi phải nằm trong khoảng từ 0 đến 120.")
            st.stop()
        if not 10 <= bmi <= 100:
            st.error("BMI phải nằm trong khoảng từ 10 đến 100. Giá trị sẽ được giới hạn theo bước xử lý ngoại lai của nhóm.")
            st.stop()
        if not 30 <= avg_glucose_level <= 400:
            st.error("Mức đường huyết phải nằm trong khoảng từ 30 đến 400 theo phạm vi nhập liệu của ứng dụng.")
            st.stop()

        work_mapping = {
            "Tư nhân": "Private",
            "Tự kinh doanh": "Self-employed",
            "Cơ quan nhà nước": "Govt_job",
            "Trẻ em": "children",
            "Chưa từng làm việc": "Never_worked",
        }
        smoking_mapping = {
            "Không rõ": "Unknown",
            "Chưa từng hút": "never smoked",
            "Đã từng hút": "formerly smoked",
            "Đang hút": "smokes",
        }
        values = {
            "age": age,
            "gender": "Female" if gender_label == "Nữ" else "Male",
            "ever_married": "Yes" if married_label == "Đã từng kết hôn" else "No",
            "hypertension": 1 if hypertension_label == "Có" else 0,
            "heart_disease": 1 if heart_disease_label == "Có" else 0,
            "work_type": work_mapping[work_label],
            "Residence_type": "Urban" if residence_label == "Thành thị" else "Rural",
            "smoking_status": smoking_mapping[smoking_label],
            "bmi": bmi,
            "avg_glucose_level": avg_glucose_level,
        }
        x_input = make_feature_row(values)
        probability = float(MODEL.predict_proba(x_input)[0, 1])
        prediction = int(probability >= current_threshold)

        st.divider()
        st.subheader("Kết quả mô hình")
        a, b = st.columns(2)
        a.metric("Xác suất mô hình ước tính", f"{probability:.1%}")
        b.metric("Ngưỡng phân loại đang dùng", f"{current_threshold:.0%}")

        if prediction == 1:
            st.error("Mô hình đưa ra cảnh báo: nhóm ĐỘT QUỴ (nhãn dự đoán = 1).")
        else:
            st.success("Mô hình dự đoán: nhóm KHÔNG ĐỘT QUỴ (nhãn dự đoán = 0).")

        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(
            "Xác suất trên là đầu ra của mô hình học máy, không phải xác suất mắc bệnh "
            "đã được hiệu chuẩn lâm sàng. Không dùng kết quả này để tự chẩn đoán hay "
            "quyết định điều trị."
        )

        # Phân cụm K-Means độc lập với nhãn dự đoán phân lớp.
        try:
            cluster_row = make_clustering_row(values)
            scaled_cluster = clustering_artifact["scaler"].transform(cluster_row)
            cluster_id = int(clustering_artifact["model"].predict(scaled_cluster)[0])
            st.subheader("Kết quả phân tầng rủi ro (K-Means Clustering)")

            if cluster_id == 0:
                st.error("🔴 **Cụm 0: Nhóm Nguy cơ Cao (Cao tuổi & Bệnh nền)**")
            elif cluster_id == 1:
                st.warning("🟡 **Cụm 1: Nhóm Nguy cơ Trung bình (Trưởng thành / Lao động)**")
            elif cluster_id == 2:
                st.success("🟢 **Cụm 2: Nhóm Nguy cơ Rất Thấp (Trẻ em / Thiếu niên)**")
            else:
                st.info(f"Bệnh nhân được xếp vào **Cụm {cluster_id}** trong mô hình K-Means (K = 3).")

            cluster_descriptions = {
                0: "Đặc điểm nhóm: Độ tuổi trung bình cao (~60,3 tuổi), tỷ lệ mắc bệnh tim mạch (10%) và cao huyết áp (18%) cao vượt trội. Tỷ lệ đột quỵ toàn cụm lên tới 8,03% (cao nhất trong dữ liệu).",
                1: "Đặc điểm nhóm: Cụm đông nhất (chiếm ~70% dữ liệu), độ tuổi trung bình khoảng 46,5 tuổi (lực lượng lao động chính). Tỷ lệ đột quỵ ở mức 5,06% (tiệm cận mức trung bình toàn dân số).",
                2: "Đặc điểm nhóm: Nhóm trẻ em và thanh thiếu niên (tuổi trung bình ~7,2 tuổi), 0% tiền sử bệnh lý nền. Tỷ lệ đột quỵ gần như bằng 0 (chỉ 0,28%).",
            }
            st.write(cluster_descriptions.get(cluster_id, "Cụm được xác định bởi mô hình K-Means."))
        except Exception as exc:
            st.warning(f"Chưa thể tính cụm cho dữ liệu nhập: {exc}")

# ---------------------------------------------------------
# TRANG PHÂN TÍCH GOM CỤM
# ---------------------------------------------------------
elif page == "Phân tích gom cụm":
    st.title("📊 Phân tích gom cụm K-Means")
    st.write("Nhóm lựa chọn K = 3 để cân bằng giữa khả năng diễn giải và quy mô các cụm.")
    st.warning(
        "Silhouette Score của K = 3 là 0,2201. Điểm số ở mức tương đối thấp, "
        "cho thấy mức độ tách biệt giữa các cụm chưa cao; kết quả nên được hiểu là "
        "phân nhóm khám phá, không phải phân loại bệnh."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Số cụm", "3")
    c2.metric("Silhouette Score", "0.2201")
    c3.metric("Tổng số bản ghi", "5.109")

    profile = pd.DataFrame({
        "Cụm": ["Cụm 0", "Cụm 1", "Cụm 2"],
        "Số bệnh nhân": [822, 3576, 711],
        "Tỷ lệ": ["16,09%", "69,99%", "13,92%"],
        "Tuổi trung bình": [60.27, 46.48, 7.16],
        "Glucose TB": [112.84, 106.93, 94.41],
        "BMI TB": [30.13, 30.18, 20.21],
        "Tỷ lệ đột quỵ": ["8,0%", "5,1%", "0,3%"],
    })
    st.dataframe(profile, use_container_width=True, hide_index=True)

    for filename, caption in [
        ("15_elbow_method.png", "Phương pháp Elbow"),
        ("16_silhouette_score.png", "Silhouette Score theo K"),
        ("17_pca_clusters.png", "Trực quan hóa cụm bằng PCA"),
        ("18_cluster_distribution.png", "Phân bố số lượng bệnh nhân theo cụm"),
        ("19_cluster_profile.png", "Hồ sơ đặc trưng của các cụm"),
        ("20_stroke_rate_by_cluster.png", "Tỷ lệ đột quỵ theo cụm"),
    ]:
        path = FIGURE_DIR / filename
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)

# ---------------------------------------------------------
# TRANG ĐÁNH GIÁ MÔ HÌNH
# ---------------------------------------------------------
elif page == "Đánh giá mô hình":
    st.title("📈 Đánh giá mô hình phân lớp")
    st.write("Các chỉ số dưới đây được lấy từ kết quả đánh giá trên tập Test gồm 1.022 mẫu.")
    metrics_table = pd.DataFrame([
        ["Logistic Regression", 0.7515, 0.1383, 0.7800, 0.2349, 0.8204],
        ["Decision Tree", 0.6977, 0.0940, 0.6000, 0.1626, 0.7114],
        ["Random Forest", 0.7867, 0.1283, 0.5800, 0.2101, 0.7853],
        ["Gradient Boosting", 0.8982, 0.1538, 0.2400, 0.1875, 0.7634],
    ], columns=["Mô hình", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
    st.dataframe(
        metrics_table.style.format({c: "{:.4f}" for c in metrics_table.columns if c != "Mô hình"}),
        use_container_width=True,
        hide_index=True,
    )
    st.success(
        "Theo tiêu chí ưu tiên Recall trên tập kiểm thử, nhóm lựa chọn Logistic Regression "
        "với Recall = 0,7800 (phát hiện 39/50 ca đột quỵ trong tập Test)."
    )
    st.error(
        "Precision = 0,1383: trong các trường hợp mô hình dự đoán đột quỵ, tỷ lệ dự đoán đúng "
        "còn thấp. Mô hình tạo nhiều cảnh báo dương tính giả, vì vậy chỉ phù hợp minh họa "
        "sàng lọc nghiên cứu và cần được đánh giá/hiệu chuẩn thêm trước mọi ứng dụng thực tế."
    )
    for filename, caption in [
        ("21_confusion_matrices.png", "Ma trận nhầm lẫn của 4 mô hình"),
        ("22_roc_curves_comparison.png", "Đường cong ROC và Precision-Recall"),
        ("24_models_metrics_comparison.png", "So sánh các chỉ số đánh giá"),
        ("25_feature_importance.png", "Độ quan trọng đặc trưng"),
    ]:
        path = FIGURE_DIR / filename
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)

st.divider()
st.caption(
    "Ứng dụng phục vụ mục đích học tập và minh họa mô hình của đề tài Stroke Prediction. "
    "Không thay thế ý kiến chuyên môn của nhân viên y tế."
)
