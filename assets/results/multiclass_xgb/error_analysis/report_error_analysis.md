# Phân tích Lỗi & Xung đột Nhãn — Mô hình XGBoost 10 Lớp (NF-UNSW-NB15-v3)

## 1. Bối cảnh & Phương pháp

- **Phạm vi kiểm tra:** Toàn bộ **2,139,422** dòng trong `data/processed/full_dedup/` (`train` + `val` + `heldout_test` = **478,513** dòng) trên đúng **47 đặc trưng hành vi thuần túy** (sau khi đã loại 6 cột leakage gồm IP×2, Timestamp×2, TTL×2).
- **Vì sao cần kiểm tra:** Pipeline tiền xử lý (`src/prepare_nf_v3_data.py`) mới chỉ loại các dòng trùng lặp *cùng nhãn* và các vector xung đột *Benign ↔ Attack*. Các vector 47 đặc trưng giống hệt nhau nhưng mang **2 nhãn tấn công khác nhau** (ví dụ `DoS` vs `Exploits`) vẫn còn tồn tại.
- **Tổng quan xung đột chính xác (exact 47-feature hash):**
  - Tổng số vector 47-chiều duy nhất: **2,138,679**
  - Số vector có $\ge 2$ nhãn tấn công khác nhau: **641** vector
  - Tổng số dòng toàn tập nằm trong các vector xung đột: **1,384 / 2,139,422** (**0.06%**)
  - Tổng số dòng trên `heldout_test` nằm trong các vector xung đột: **308 / 478,513** (**0.06%**)

## 2. Top nhầm lẫn của Mô hình 10 Lớp trên Tập Test (Val-Tuned Multipliers)

Tập trung 5 lớp target bài báo (bảng đầy đủ lưu tại `table_top_confusions.csv`):

| True Class | Support | Top-1 Nhầm sang | Số lượng (% Support) | Top-2 Nhầm sang | Số lượng (% Support) | Top-3 Nhầm sang | Số lượng (% Support) |
|---|---:|---|---:|---|---:|---|---:|
| `DoS` *(Target)* | 1,324 | `Exploits` | 455 (34.37%) | `Fuzzers` | 263 (19.86%) | `Reconnaissance` | 71 (5.36%) |
| `Backdoor` *(Target)* | 1,025 | `Fuzzers` | 280 (27.32%) | `Exploits` | 279 (27.22%) | `Reconnaissance` | 86 (8.39%) |
| `Analysis` *(Target)* | 274 | `Exploits` | 83 (30.29%) | `Fuzzers` | 7 (2.55%) | `DoS` | 5 (1.82%) |
| `Exploits` *(Target)* | 9,544 | `Fuzzers` | 1,360 (14.25%) | `Reconnaissance` | 400 (4.19%) | `Analysis` | 172 (1.80%) |
| `Reconnaissance` *(Target)* | 3,776 | `Fuzzers` | 660 (17.48%) | `Exploits` | 349 (9.24%) | `Analysis` | 60 (1.59%) |
| `Fuzzers` | 7,394 | `Exploits` | 321 (4.34%) | `Backdoor` | 145 (1.96%) | `Reconnaissance` | 109 (1.47%) |
| `Generic` | 1,806 | `Fuzzers` | 207 (11.46%) | `Exploits` | 187 (10.35%) | `Reconnaissance` | 52 (2.88%) |
| `Shellcode` | 534 | `Fuzzers` | 85 (15.92%) | `Exploits` | 54 (10.11%) | `Reconnaissance` | 32 (5.99%) |
| `Worms` | 35 | `Exploits` | 10 (28.57%) | — | — | — | — |
| `Benign` | 452,801 | `Exploits` | 11 (0.00%) | `Shellcode` | 4 (0.00%) | `DoS` | 2 (0.00%) |

## 3. Tỷ lệ Xung đột Nhãn Chính xác (Exact 47-Feature Conflicts) theo Lớp

| Class | Toàn tập: Số dòng | Toàn tập: Dòng xung đột | **Toàn tập: % Xung đột** | Test: Support | Test: Dòng xung đột | **Test: % Xung đột** |
|---|---:|---:|---:|---:|---:|---:|
| `Benign` | 2,024,458 | 0 | **0.00%** | 452,801 | 0 | **0.00%** |
| `Exploits` | 42,651 | 297 | **0.70%** | 9,544 | 71 | **0.74%** |
| `Fuzzers` | 33,044 | 220 | **0.67%** | 7,394 | 52 | **0.70%** |
| `Reconnaissance` | 16,878 | 123 | **0.73%** | 3,776 | 28 | **0.74%** |
| `Generic` | 8,063 | 408 | **5.06%** | 1,806 | 94 | **5.20%** |
| `DoS` | 5,945 | 45 | **0.76%** | 1,324 | 4 | **0.30%** |
| `Backdoor` | 4,621 | 279 | **6.04%** | 1,025 | 54 | **5.27%** |
| `Shellcode` | 2,378 | 11 | **0.46%** | 534 | 5 | **0.94%** |
| `Analysis` | 1,226 | 0 | **0.00%** | 274 | 0 | **0.00%** |
| `Worms` | 158 | 1 | **0.63%** | 35 | 0 | **0.00%** |

### Top cặp nhãn tấn công có Vector 47 đặc trưng trùng hệt nhau

| Lớp gốc (A) | Vector cũng xuất hiện với nhãn (B) | Số dòng của A bị trùng vector với B |
|---|---|---:|
| `Generic` | `Backdoor` | 241 |
| `Backdoor` | `Generic` | 241 |
| `Exploits` | `Generic` | 150 |
| `Generic` | `Exploits` | 150 |
| `Exploits` | `Fuzzers` | 135 |
| `Fuzzers` | `Exploits` | 135 |
| `Fuzzers` | `Reconnaissance` | 78 |
| `Reconnaissance` | `Fuzzers` | 78 |
| `Exploits` | `Reconnaissance` | 75 |
| `Reconnaissance` | `Exploits` | 75 |

## 4. Cận trên Lý thuyết (Majority-Vote trên Hash 47 Đặc trưng) vs Thực tế Test

> **Lưu ý phương pháp luận:** Cận trên `Max_Recall_Upper_Bound` dưới đây là **cận trên lạc quan (optimistic upper bound)**: chỉ tính lỗi khi 2 dòng có 47 đặc trưng *trùng khớp tuyệt đối*, và nhãn đa số được gán bằng cách nhìn toàn bộ `2,139,422` dòng (bao gồm cả tập test). Chỉ số này dùng để đo **giới hạn thông tin của dữ liệu**, không phải hiệu năng dự báo.

| Class | Support | Unavoidable Errors | Max Recall Upper Bound | Actual Recall (XGB 10-Class) | Actual F1 | Gap (Upper - Actual Recall) |
|---|---:|---:|---:|---:|---:|---:|
| `Benign` | 452,801 | 0 | 1.0000 | 1.0000 | **1.0000** | **0.0000** |
| `Exploits` *(Target)* | 9,544 | 0 | 1.0000 | 0.7534 | **0.7780** | **0.2466** |
| `Fuzzers` | 7,394 | 33 | 0.9955 | 0.9003 | **0.7872** | **0.0952** |
| `Reconnaissance` *(Target)* | 3,776 | 26 | 0.9931 | 0.6965 | **0.7346** | **0.2966** |
| `Generic` | 1,806 | 42 | 0.9767 | 0.7043 | **0.7608** | **0.2724** |
| `DoS` *(Target)* | 1,324 | 4 | 0.9970 | 0.3663 | **0.4556** | **0.6307** |
| `Backdoor` *(Target)* | 1,025 | 54 | 0.9473 | 0.2732 | **0.3498** | **0.6741** |
| `Shellcode` | 534 | 5 | 0.9906 | 0.6086 | **0.6828** | **0.3820** |
| `Analysis` *(Target)* | 274 | 0 | 1.0000 | 0.6423 | **0.4490** | **0.3577** |
| `Worms` | 35 | 0 | 1.0000 | 0.7143 | **0.7042** | **0.2857** |

## 5. Kết luận rút ra từ số liệu thực nghiệm

1. **Xung đột vector trùng tuyệt đối trên 47 đặc trưng rất nhỏ (`0.06%` toàn tập) và KHÔNG giải thích phần lớn lỗi của `DoS`, `Backdoor`, `Analysis`:** Toàn bộ `2,139,422` dòng chỉ có **641** vector trùng nhau mang $\ge 2$ nhãn tấn công (`1,384` dòng toàn tập, `308` dòng trên test). `Analysis` có **0.00%** trùng tuyệt đối trên test (cận trên Recall `1.0000`), `DoS` chỉ có **0.30%** (cận trên `0.9970`), còn `Backdoor` và `Generic` tuy cao nhất nhưng cũng chỉ ở mức **5.27%** (cận trên `0.9473`) và **5.20%** (cận trên `0.9767`, cặp trùng nhiều nhất là `Generic` ↔ `Backdoor`: `241` dòng).
2. **Phần lớn lỗi đến từ vùng đặc trưng gần nhau / chồng lấn liên tục và mất cân bằng lớp, đặc biệt quanh `Exploits` và `Fuzzers`:** Khoảng cách giữa cận trên lý thuyết và Recall thực tế rất lớn ở `DoS` (`Gap = 0.6307`) và `Backdoor` (`Gap = 0.6741`). Trên test, `DoS` (`1,324` dòng) bị kéo về `Exploits` (`455` dòng = `34.37%`) và `Fuzzers` (`263` dòng = `19.86%`); `Backdoor` (`1,025` dòng) bị chia về `Fuzzers` (`280` = `27.32%`) và `Exploits` (`279` = `27.22%`); `Exploits` (`9,544` dòng, cận trên `1.0000`, trùng tuyệt đối `0.74%`) cũng nhầm ngược sang `Fuzzers` `1,360` dòng (`14.25%`).
3. **Cơ chế khiến `Analysis` có F1 thấp (`0.4490`) khác với `DoS`/`Backdoor`:** `Analysis` thực tế đạt Recall **0.6423** (bắt được `176 / 274` mẫu test, chỉ mất `83` mẫu sang `Exploits`), nhưng **F1 thấp vì Precision kém** (`0.3451`, `334` ca báo nhầm từ các lớp lớn như `Exploits`=`172`, `Fuzzers`=`67`, `Reconnaissance`=`60` đổ sang `Analysis`). Ngược lại, `DoS` (`Recall=0.3663`) và `Backdoor` (`Recall=0.2732`) bị **mất Recall nặng** do bị các lớp đa số nuốt.
4. **Xác nhận tính toàn vẹn bước tiền xử lý nhị phân:** `Benign` có đúng **0** dòng xung đột vector với bất kỳ lớp tấn công nào (`0.00%`), lý giải vì sao phát hiện nhị phân suy ra (`Benign` vs `Any Attack`) đạt `F1 = 0.9995` (`FP=16`, `FN=8`), còn bài toán khó thực sự nằm ở việc tách ranh giới giữa các họ tấn công với nhau khi chỉ dùng 47 đặc trưng NetFlow thuần túy.
