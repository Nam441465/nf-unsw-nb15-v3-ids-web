# NF-UNSW-NB15-v3 IDS — Web Demo 3 Giai đoạn (IT3150)

- **Sinh viên thực hiện:** Nguyễn Hải Nam (`202416573`)
- **Giảng viên hướng dẫn:** Nguyễn Thị Thu Giang
- **Bản chạy live (Render):** https://nf-unsw-nb15-v3-ids.onrender.com/

## Mô hình & Tính năng

- **Tab 1 — Báo cáo 3 Giai đoạn:** Tổng hợp bảng số liệu, ma trận nhầm lẫn, phân tích lỗi và 15 biểu đồ kết quả (Giai đoạn 0–3).
- **Tab 2 — Mô phỏng Live & Stress Test CSV:** Nạp file CSV 47/55 cột hoặc 3 tập mẫu sẵn có (`1,500` hỗn hợp, `1,000` 5 lớp mục tiêu, `600` lớp hiếm/khó) để suy luận đồng thời:
  - **Giai đoạn 1 & 2:** 5 bộ dò M1 RF (Without SMOTE), 5 bộ dò M1 RF (With SMOTE 1:1), 5 bộ dò M2 XGBoost (`Paper-Ratio`) + `OR-Ensemble`.
  - **Giai đoạn 3:** M3 XGBoost (10 lớp), Random Forest (10 lớp), Multinomial Logistic Regression (10 lớp).

---

## 1. Chạy trực tiếp trên Localhost (đủ 18/18 mô hình)

Yêu cầu Python 3.10–3.12:

```bash
pip install -r requirements.txt
python app.py --host 127.0.0.1 --port 7860
```

Mở trình duyệt tại `http://127.0.0.1:7860`.

---

## 2. Chạy bằng Docker

```bash
docker build -t nf-unsw-nb15-v3-ids .

# Đầy đủ 18/18 mô hình (khuyến nghị RAM >= 2 GB)
docker run --rm -p 7860:7860 nf-unsw-nb15-v3-ids

# Chế độ tiết kiệm RAM (< 512 MB, 17/18 mô hình live, tắt inference RF 10 lớp)
docker run --rm -p 7860:7860 -e RENDER=true -e LOAD_RF_10=0 nf-unsw-nb15-v3-ids
```

---

## 3. Triển khai trên Render (Free 512 MB)

Cấu hình chuẩn được định nghĩa sẵn trong `render.yaml`:
- `runtime: docker`, `plan: free`, `healthCheckPath: /health`
- Biến môi trường `RENDER=true` và `LOAD_RF_10=0` để giữ mức RAM ổn định ~`319 MB` (< `512 MB` giới hạn gói Free) trong khi vẫn giữ đầy đủ kết quả đánh giá của `Random Forest (10 lớp)` ở Tab 1.
