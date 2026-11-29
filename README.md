# movieseg

Bài tập lớn môn **Khai phá và phân tích dữ liệu** — đề tài **Cluster-Aware Movie Recommendation on MovieLens**.

Câu hỏi trung tâm:
> Phân cụm người dùng trước rồi gợi ý trong từng cụm có tốt hơn gợi ý trên toàn bộ dữ liệu không, và nhóm người xem nào được lợi nhất?

## Nội dung chính

- **EDA:** Khám phá MovieLens 1M, độ thưa ma trận tương tác, phân phối điểm, quan hệ nhân khẩu học và thể loại.
- **Phân khúc khán giả (RQ1):** Vector sở thích thể loại trên tập train, thống kê Hopkins, so sánh thuật toán phân cụm, kiểm định độ ổn định (ARI) và Chi-square với nhân khẩu học.
- **Luật kết hợp (RQ2):** FP-Growth trên tập đánh giá tích cực (`rating >= 4.0`) cho cả phim và thể loại; so sánh định lượng luật toàn cục và luật theo từng cụm.
- **Hệ thống gợi ý (RQ3):** Baseline, Item-based CF, Matrix Factorization (SGD, tinh chỉnh trên validation), Cluster-Aware MF và khung NCF (PyTorch). Đánh giá thống nhất qua `src/recsys.py` (RMSE, MAE, Precision@10, Recall@10, NDCG@10, Coverage, Diversity, Novelty).
- **Demo local:** Backend FastAPI (`api/main.py`) và giao diện Next.js 5 tab (`ui/`).

## Cấu trúc thư mục

```text
movieseg/
├── api/
│   ├── config.json
│   └── main.py
├── data/
│   ├── raw/                        # MovieLens 1M
│   └── processed/                  # train/val/test.parquet (seed 42)
├── models/
│   └── v1/                         # Artifacts (.joblib, .parquet, metrics.json)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_clustering.ipynb
│   ├── 03_association_rules.ipynb
│   ├── 04_recommender_models.ipynb
│   ├── 05_evaluation_and_insights.ipynb
│   └── 06_latent_space.ipynb
├── results/                        # Bảng kết quả thực nghiệm (.csv, .json)
├── src/
│   ├── download_data.py
│   ├── split.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── latent_clusters.py
│   ├── check_genre_mapping.py
│   ├── rules.py
│   ├── recsys.py
│   ├── significance.py
│   ├── mf.py
│   ├── tune_mf.py
│   ├── tune_cluster.py
│   ├── rq3_tables.py
│   ├── cold_start.py
│   ├── new_movies.py
│   ├── itemcf.py
│   ├── ncf.py
│   ├── train.py
│   └── generate_v1_extras.py
├── tests/
├── ui/
├── run_all.ps1
└── requirements.txt
```

## Cài đặt

Yêu cầu Python 3.11 và Node.js LTS.

```bash
pip install -r requirements.txt
python -m src.download_data --dataset ml-1m
python -m src.split
```

Chỉ chạy `python -m src.split` một lần để tạo bộ chia dùng chung `data/processed/{train,val,test}.parquet` (70/10/20, seed 42).

## Chạy pipeline và kiểm thử

Huấn luyện toàn bộ mô hình và xuất artifacts vào `models/v1/`:

```bash
python -m src.train --out models/v1
python -m src.generate_v1_extras
```

Các lệnh chạy lẻ cho từng thành phần Mốc 1:

```bash
python -m src.tune_mf --out models/v1
python -m src.train --itemcf-only --out models/v1
python -m src.rules --out models/v1
python -m src.ncf --smoke-test
python -m pytest -q
```

Kiểm tra PyTorch / CUDA cho NCF (`--device auto` mặc định dùng CUDA nếu có, ngược lại dùng CPU):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Chạy Demo Local

Khởi động nhanh cả Backend (cổng 8000) và Frontend (cổng 3000) bằng một lệnh trên PowerShell:

```powershell
.\run_all.ps1
```

Hoặc chạy riêng từng dịch vụ:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```bash
cd ui
npm install
npm run dev
```

API docs tại `http://127.0.0.1:8000/docs`, giao diện web tại `http://localhost:3000`.

## Số liệu đánh giá

Mọi số liệu thí nghiệm đọc trực tiếp từ file kết quả do pipeline sinh ra (`models/v1/metrics.json`, `models/v1/rules_comparison.json`, `models/v1/eda_stats.json`), không chép tay số cố định vào README.
