# Phân tích và Dự đoán Bệnh Đột Quỵ (Stroke Prediction)

## 📌 Giới thiệu đồ án
Đồ án tập trung vào việc áp dụng các thuật toán Học máy (Machine Learning) để dự đoán khả năng mắc bệnh đột quỵ dựa trên các chỉ số sức khỏe của bệnh nhân.

**Dữ liệu:** [Stroke Prediction Dataset trên Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

## 📁 Cấu trúc thư mục
- `data/`: Chứa dữ liệu gốc và dữ liệu đã qua tiền xử lý.
- `notebooks/`: Chứa các Jupyter Notebook dùng để phân tích EDA, tiền xử lý, và huấn luyện mô hình.
- `src/`: Mã nguồn chính của dự án, được tổ chức khoa học theo từng chức năng riêng biệt:
  - `data/`: Các script tải, đọc và làm sạch dữ liệu.
  - `features/`: Các script trích xuất và biến đổi đặc trưng (Feature Engineering).
  - `models/`: Các script huấn luyện (train) và đánh giá mô hình học máy.
  - `visualization/`: Các hàm hỗ trợ vẽ biểu đồ và trực quan hóa kết quả.
  - `utils/`: Các hàm tiện ích nhỏ được sử dụng chung (như logging, config,...).
- `models/`: Chứa các mô hình đã được huấn luyện.
- `reports/figures/`: Nơi lưu trữ các biểu đồ, hình ảnh trực quan hóa sinh ra từ quá trình phân tích dữ liệu.
- `app/`: Chứa mã nguồn ứng dụng web minh họa (Streamlit). Trong này có thư mục `static/` để chứa hình ảnh/logo của web.

## 🚀 Hướng dẫn cài đặt và chạy ứng dụng

1. **Cài đặt thư viện**
   Mở terminal và chạy lệnh sau để cài đặt các thư viện cần thiết:
   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Chạy ứng dụng minh họa**
   Di chuyển vào thư mục dự án và chạy lệnh:
   ```bash
   streamlit run app/app.py
   ```