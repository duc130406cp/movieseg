# movieseg - Phân tích khán giả và gợi ý phim trên MovieLens

Bài tập lớn môn **Khai phá và phân tích dữ liệu**  
Đề tài: **Cluster-Aware Movie Recommendation on MovieLens** (Gợi ý phim theo cụm người xem: kết hợp phân khúc khán giả, luật kết hợp và Matrix Factorization).

Đề tài trả lời câu hỏi:
> **Phân cụm người dùng trước rồi gợi ý trong từng cụm có tốt hơn gợi ý trên toàn bộ dữ liệu không, và nhóm người xem nào được lợi nhất?**

---

## Nội dung thực hiện

- **Khám phá và hiểu dữ liệu (EDA):** Kiểm tra cấu trúc tập dữ liệu MovieLens 1M, đo độ thưa của ma trận tương tác (> 95%), phân tích phân phối điểm và kiểm tra mối liên hệ giữa nhân khẩu học (tuổi, giới tính) với thể loại phim.
- **Phân khúc người xem (RQ1):**
  - Tạo vector sở thích thể loại chỉ từ tập train để tránh rò rỉ dữ liệu sang tập test.
  - Kiểm tra tính khả phân cụm bằng thống kê Hopkins ($H \approx 0.73$).
  - Chọn số cụm $k$ bằng phương pháp Elbow và hệ số Silhouette.
  - Phân tích đặc trưng từng cụm và kiểm định Chi-square với các biến nhân khẩu học.
- **Khai phá luật kết hợp (RQ2):**
  - Chuyển đổi lịch sử đánh giá tích cực ($\ge 4.0$) thành các giỏ giao dịch.
  - Dùng thuật toán FP-Growth khai phá luật toàn cục và luật riêng trong từng cụm.
  - So sánh sự khác nhau giữa luật chung và luật theo cụm, hỗ trợ tra cứu luật theo phim.
- **Mô hình gợi ý phim (RQ3):**
  - Xây dựng mô hình Baseline (kết hợp độ lệch người dùng và độ lệch phim).
  - Cài đặt mô hình Matrix Factorization (tối ưu bằng SGD với hàm mất mát có điều chuẩn $L_2$).
  - Thử nghiệm mô hình gợi ý theo cụm (`ClusterAwareMF`).
  - Đánh giá bằng các độ đo: RMSE, MAE (cho dự đoán điểm) và Precision@10, NDCG@10, Catalog Coverage (cho xếp hạng Top-10).
- **Thử nghiệm nâng cao và người dùng mới (Cold-Start):**
  - Phân cụm người dùng trên không gian vector ẩn $p_u$ từ Matrix Factorization.
  - Mô phỏng kịch bản người dùng mới: suy luận cụm từ vài phim yêu thích ban đầu để đưa ra gợi ý.
- **Triển khai mô phỏng (Local Demo):**
  - Xây dựng API phục vụ mô hình bằng FastAPI (`api/main.py`).
  - Chuẩn bị khung giao diện web bằng Next.js (`ui/`).
  - Viết bộ kiểm thử tự động với pytest (20 test cases).

---

## Cấu trúc thư mục

```text
movieseg/
├── api/
│   └── main.py                     # API FastAPI phục vụ gợi ý, phân cụm và luật
├── data/
│   ├── raw/                        # Thư mục chứa dữ liệu thô MovieLens 1M
│   └── processed/                  # Dữ liệu trung gian sau xử lý
├── models/
│   └── v1/                         # File mô hình (.joblib), metadata (.parquet) và metrics.json
├── notebooks/
│   ├── 01_eda.ipynb                # Khám phá dữ liệu và độ thưa ma trận
│   ├── 02_clustering.ipynb         # Phân cụm khán giả và phân tích nhân khẩu học (RQ1)
│   ├── 03_association_rules.ipynb  # Khai phá luật kết hợp toàn cục và theo cụm (RQ2)
│   ├── 04_recommender_models.ipynb # Mô hình Baseline, Matrix Factorization, Cluster MF (RQ3)
│   └── 05_evaluation_and_insights.ipynb # Không gian ẩn, cold-start và tổng kết kết quả
├── references/                     # Bản đề xuất đề tài nội bộ (được gitignore)
│   ├── cluster_aware_movie_recommendation_proposal.md
│   └── project_proposal_movielens.pdf
├── src/                            # Mã nguồn chính của bài tập lớn
│   ├── __init__.py
│   ├── download_data.py            # Tải và giải nén MovieLens 1M
│   ├── preprocessing.py            # Tiền xử lý, chia train/test, tạo ma trận thể loại
│   ├── clustering.py               # Thuật toán phân cụm, Hopkins, Silhouette, Chi-square
│   ├── rules.py                    # Khai phá luật kết hợp FP-Growth
│   ├── recsys.py                   # Mô hình Baseline và các hàm tính độ đo
│   ├── mf.py                       # Matrix Factorization và ClusterAwareMF
│   └── train.py                    # Script huấn luyện offline và lưu artifacts
├── tests/                          # Kiểm thử tự động với pytest
│   ├── test_api.py
│   ├── test_clustering.py
│   ├── test_mf.py
│   ├── test_preprocessing.py
│   └── test_rules.py
├── ui/                             # Giao diện web mô phỏng (Next.js)
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
- Python 3.10 hoặc 3.11
- Node.js (nếu chạy phần web trong thư mục `ui/`)
- Bộ dữ liệu MovieLens 1M (tải tự động bằng script có sẵn)

### 2. Cài đặt môi trường Python

```bash
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

### 3. Tải dữ liệu MovieLens 1M

```bash
python -m src.download_data --dataset ml-1m
```

Dữ liệu sẽ được tải về và giải nén vào thư mục `data/raw/ml-1m/`.

---

## Chạy notebook và demo

### Bước 1: Huấn luyện và sinh model artifacts
Backend cần các file mô hình và metadata đã được huấn luyện để có thể phục vụ dự đoán.

**Thao tác trong VS Code:**
Mở các file trong thư mục `notebooks/` bằng giao diện VS Code và chọn **Run All** (hoặc bấm biểu tượng chạy tất cả cell trên thanh công cụ notebook):
- `notebooks/01_eda.ipynb`: Phân tích khám phá dữ liệu, phân phối điểm và độ thưa ma trận.
- `notebooks/02_clustering.ipynb`: Phân cụm khán giả, chọn số cụm k và kiểm định nhân khẩu học (RQ1).
- `notebooks/03_association_rules.ipynb`: Khai phá luật kết hợp toàn cục và theo từng cụm (RQ2).
- `notebooks/04_recommender_models.ipynb`: Huấn luyện Baseline, Global MF, Cluster MF và so sánh độ đo (RQ3).
- `notebooks/05_evaluation_and_insights.ipynb`: Phân cụm không gian ẩn, mô phỏng cold-start và tổng kết.

**Lệnh tự động chạy trong Terminal của VS Code:**
Nếu muốn chạy tự động toàn bộ pipeline huấn luyện và xuất các file mô hình vào `models/v1/` mà không cần mở từng notebook:

```bash
python -m src.train --out models/v1
```

Quá trình này sẽ sinh ra:
- Các file mô hình: `baseline_model.joblib`, `global_mf.joblib`, `cluster_mf.joblib`, `cluster_model.joblib`
- Các bảng metadata: `cluster_profiles.parquet`, `user_clusters.parquet`, `movies_meta.parquet`, `users_meta.parquet`
- File kết quả đánh giá: `metrics.json`

Hoặc nếu muốn chạy tự động và cập nhật lại toàn bộ các notebook trực tiếp từ terminal:

```powershell
Get-ChildItem notebooks/*.ipynb | ForEach-Object { python -m jupyter nbconvert --to notebook --execute --inplace $_.FullName }
```

### Bước 2: Chạy Backend
Mở một cửa sổ Terminal mới trong VS Code:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend sẽ khởi chạy tại:
- Kiểm tra trạng thái: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- API Documentation (Swagger): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Bảng metrics mô hình: [http://127.0.0.1:8000/models/metrics](http://127.0.0.1:8000/models/metrics)

Một số endpoint chính:
- `GET /users/{user_id}/cluster`: Xem người dùng thuộc cụm nào và đặc trưng cụm.
- `GET /users/{user_id}/recommendations?k=10&model=cluster`: Gợi ý top-10 phim theo mô hình (`cluster`, `mf` hoặc `baseline`).
- `POST /recommend/cold-start`: Gửi danh sách phim yêu thích của người dùng mới, hệ thống gán cụm và trả về gợi ý.
- `GET /rules?movie_id=260&min_lift=1.2`: Tra cứu các luật kết hợp liên quan đến một bộ phim.

### Bước 3: Chạy kiểm thử tự động
Mở một cửa sổ Terminal và chạy:

```bash
python -m pytest tests/
```

---

## Kết quả thí nghiệm và nhận xét

Bảng kết quả đánh giá trên tập test độc lập:

| Độ đo | Baseline | Global MF | Cluster-Aware MF | Nhận xét |
| :--- | :---: | :---: | :---: | :--- |
| **RMSE (dự đoán điểm)** | 1.0152 | 1.0217 | 1.0436 | Sai số dự đoán điểm của các mô hình ở mức tương đương |
| **MAE (dự đoán điểm)** | 0.8238 | 0.8280 | 0.8523 | Không có sự chênh lệch lớn giữa mô hình cụm và toàn cục |
| **Precision@10 (xếp hạng)** | 0.0050 | 0.0035 | 0.0055 | Mô hình theo cụm có độ chính xác top-10 nhỉnh hơn |
| **NDCG@10 (chất lượng thứ hạng)** | 0.0177 | 0.0153 | 0.0195 | Thứ hạng phim phù hợp trong top-10 được cải thiện |
| **Catalog Coverage@10 (độ phủ)** | 0.26% | 0.59% | **2.03%** | Mô hình theo cụm gợi ý được nhiều phim khác nhau hơn |

### Tóm tắt câu trả lời cho đề tài
1. **Gợi ý theo cụm có tốt hơn gợi ý toàn cục không?**  
   Về sai số điểm số (RMSE, MAE), gợi ý theo cụm không thắng mô hình toàn cục. Tuy nhiên, về chất lượng danh sách Top-10 gợi ý, **gợi ý theo cụm giúp tăng độ phủ danh mục và độ đa dạng**, hạn chế việc hệ thống chỉ lặp đi lặp lại các phim bom tấn phổ biến.
2. **Nhóm khán giả nào được lợi nhất?**  
   - Người xem có gu phim riêng (như phim tài liệu, phim nghệ thuật, phim kinh dị) khi gợi ý trong cụm sẽ nhận được các phim đúng sở thích ngách hơn.
   - Người dùng mới (Cold-Start) khi chọn 2-3 phim ban đầu có thể được gán vào cụm tương ứng để nhận danh sách gợi ý phù hợp ngay từ đầu.
