# Phân tích và Dự đoán Bệnh Đột Quỵ (Stroke Prediction)

## 📌 Giới thiệu đồ án
Đồ án tập trung vào việc áp dụng các thuật toán Học máy (Machine Learning) để phân tích dữ liệu lâm sàng, phân tầng nguy cơ bằng gom cụm K-Means và dự đoán khả năng mắc bệnh đột quỵ dựa trên các chỉ số sức khỏe của bệnh nhân.

**Bộ dữ liệu:** [Stroke Prediction Dataset trên Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

## 📁 Cấu trúc thư mục
- `data/`: Chứa dữ liệu gốc (`data/raw/`) và dữ liệu đã qua tiền xử lý (`data/processed/`). *(Không đẩy lên GitHub theo `.gitignore`)*.
- `notebooks/`: Chứa 5 Jupyter Notebook theo đúng thứ tự thực hiện:
  - `01_Exploratory_Data_Analysis.ipynb`: Khám phá dữ liệu (EDA).
  - `02_Data_Visualization.ipynb`: Trực quan hóa dữ liệu.
  - `03_Data_Preprocessing.ipynb`: Tiền xử lý dữ liệu (KNN Imputer, IQR Capping BMI, One-Hot, StandardScaler & SMOTE).
  - `04_Model_Training.ipynb`: Huấn luyện, tinh chỉnh và so sánh 4 mô hình phân lớp (chọn Logistic Regression theo Recall).
  - `05_Clustering.ipynb`: Gom cụm phân tầng nguy cơ bằng K-Means ($K = 3$).
- `models/`: Chứa các mô hình đã huấn luyện sẵn (`best_stroke_model.joblib`, `kmeans_clustering.joblib`) và bảng kết quả `model_comparison_results.csv`.
- `figures/`: Nơi lưu trữ toàn bộ biểu đồ sinh ra từ quá trình phân tích, huấn luyện và gom cụm.
- `src/`: Mã nguồn tiện ích của dự án.
- `app/`: Chứa mã nguồn ứng dụng web minh họa Streamlit (`app/app.py`).

## 🚀 Hướng dẫn cài đặt và chạy dự án sau khi Clone

### Bước 1: Clone repository về máy
```bash
git clone https://github.com/QuangVinhDK3/Stroke_Prediction.git
cd Stroke_Prediction
```

### Bước 2: Cài đặt thư viện
*(Khuyến nghị tạo môi trường ảo Python trước khi cài đặt)*
```bash
# Tạo và kích hoạt môi trường ảo (tùy chọn)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Cài đặt các thư viện cần thiết
python -m pip install -r requirements.txt
```

### Bước 3: Chạy dự án (chọn 1 trong 2 cách)

#### Cách 1: Chạy thẳng Web App Demo *(Khuyên dùng để kiểm tra nhanh)*
Vì thư mục `models/` đã chứa sẵn 2 mô hình đã huấn luyện, bạn có thể chạy ngay giao diện Web Streamlit mà không cần chạy lại notebook:
```bash
streamlit run app/app.py
```
Sau đó mở trình duyệt theo đường dẫn hiển thị trên terminal (mặc định `http://localhost:8501`).

#### Cách 2: Chạy lại toàn bộ các Notebook từ đầu (`01` → `05`)
Do file dữ liệu thô không được lưu trên GitHub (`.gitignore`), bạn thực hiện các bước sau:
1. Tải file `healthcare-dataset-stroke-data.csv` từ [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) và đặt vào thư mục `data/raw/`.
2. Mở VS Code hoặc Jupyter Notebook và chạy lần lượt các file theo đúng thứ tự:
   - `notebooks/01_Exploratory_Data_Analysis.ipynb`
   - `notebooks/02_Data_Visualization.ipynb`
   - `notebooks/03_Data_Preprocessing.ipynb` *(tạo dữ liệu sạch, tập Train SMOTE và Test vào `data/processed/`)*
   - `notebooks/04_Model_Training.ipynb` *(huấn luyện lại mô hình và cập nhật `models/best_stroke_model.joblib`)*
   - `notebooks/05_Clustering.ipynb` *(huấn luyện lại K-Means và cập nhật `models/kmeans_clustering.joblib`)*
3. Chạy lại Web App bằng lệnh:
```bash
python -m streamlit run app/app.py
```

