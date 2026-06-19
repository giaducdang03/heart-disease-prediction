# Heart Disease Prediction — Streamlit Web App (HW3)

Web app dự đoán bệnh tim từ 13 chỉ số lâm sàng, dùng 8 mô hình ML + Ensemble
(Soft Voting). Nhập giá trị **thô** → app tự scale đúng như dữ liệu huấn luyện →
mô hình dự đoán → hiển thị biểu đồ confidence và accuracy từng mô hình.

## Chạy local

```bash
pip install -r requirements.txt
streamlit run hw3.py
```

## Cấu trúc

| File | Vai trò |
|---|---|
| `hw3.py` | Web app Streamlit (file chính). Tự train lại nếu thiếu `models.joblib`. |
| `hw3_train.py` | Train 8 model + Ensemble → `models.joblib` |
| `reverse_scaler.py` | Khôi phục phép scale gốc → `scaler_params.json` |
| `models.joblib` | Mô hình đã train |
| `scaler_params.json` | Tham số scale raw → scaled (JSON, an toàn version) |
| `Data_raw/` | Dữ liệu train/val/test (đã scale) |
| `requirements.txt` | Thư viện cần cài |

## Deploy lên Streamlit Community Cloud (lấy link công khai)

1. **Đưa thư mục HW3 lên GitHub** (xem phần dưới).
2. Vào <https://share.streamlit.io> → đăng nhập bằng GitHub.
3. **New app** → chọn repo, branch, và **Main file path** trỏ tới `hw3.py`
   (nếu HW3 nằm trong thư mục con, ghi đúng đường dẫn, ví dụ
   `S11_ML and DL/HW3/hw3.py`).
4. **Deploy**. Sau ~1–2 phút sẽ có link dạng
   `https://<tên-app>.streamlit.app` → đây là **LINK WEB APP** để nộp.

> App đã được viết để **tự train lại từ `Data_raw/`** nếu `models.joblib`
> không load được (phòng khi lệch version trên cloud), nên không lo lỗi pickle.

### Đưa code lên GitHub

```bash
cd "S11_ML and DL/HW3"
git init
git add .
git commit -m "HW3 heart disease streamlit app"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```
