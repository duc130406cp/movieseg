# movieseg - Phân tích khán giả và gợi ý phim trên MovieLens

Bài tập lớn môn **Khai phá và phân tích dữ liệu**  
Đề tài: **Cluster-Aware Movie Recommendation on MovieLens** (Gợi ý phim theo cụm người xem: kết hợp phân khúc khán giả, luật kết hợp và Matrix Factorization).

Đề tài trả lời câu hỏi:
> **Phân cụm người dùng trước rồi gợi ý trong từng cụm có tốt hơn gợi ý trên toàn bộ dữ liệu không, và nhóm người xem nào được lợi nhất?**

---

## Nội dung thực hiện

- **Khám phá và hiểu dữ liệu (EDA):** Kiểm tra cấu trúc tập dữ liệu MovieLens 1M, đo độ thưa của ma trận tương tác (> 95%), phân tích phân phối điểm và kiểm tra mối liên hệ giữa nhân khẩu học (tuổi, giới tính, nghề nghiệp) với thể loại phim.
- **Phân khúc người xem (RQ1):**
  - Tạo vector sở thích thể loại chỉ từ tập train (split chung) để tránh rò rỉ dữ liệu.
  - Kiểm tra tính khả phân cụm bằng thống kê Hopkins lấy mẫu trên simplex, so với dữ liệu đối chứng xáo cột.
  - Chọn số cụm $k$ bằng Elbow, Silhouette, Davies-Bouldin, kích thước cụm và độ ổn định (ARI theo seed và theo mẫu con).
  - So sánh K-means, GMM và phân cấp; kiểm tra độ nhạy theo ngưỡng tạo vector.
  - Phân tích đặc trưng từng cụm; kiểm định Chi-square (kèm kiểm định hoán vị) và Cramér's V với giới tính, tuổi, nghề nghiệp.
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
  - Phân cụm người dùng trên không gian vector ẩn $p_u$ từ Matrix Factorization đã tinh chỉnh, so sánh gợi ý theo cụm ẩn và cụm thể loại (kèm kiểm định Wilcoxon).
  - Tương đồng phim trong không gian $q_i$ (PCA, t-SNE, kiểm tra các phần của cùng series).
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
│   ├── v1/                         # File mô hình (.joblib), metadata (.parquet), metrics.json, rq1_clustering.json
│   └── v2/                         # MF đã tinh chỉnh (global_mf/) và tuning.json do src.tune_mf sinh ra
├── notebooks/
│   ├── 01_eda.ipynb                # Khám phá dữ liệu và độ thưa ma trận
│   ├── 02_clustering.ipynb         # Phân cụm khán giả và phân tích nhân khẩu học (RQ1)
│   ├── 03_association_rules.ipynb  # Khai phá luật kết hợp toàn cục và theo cụm (RQ2)
│   ├── 04_recommender_models.ipynb # Mô hình Baseline, Matrix Factorization, Cluster MF (RQ3)
│   ├── 05_evaluation_and_insights.ipynb # Cold-start và tổng kết kết quả
│   └── 06_latent_space.ipynb       # Phân cụm trên không gian ẩn p_u, tương đồng phim q_i
├── references/                     # Bản đề xuất đề tài nội bộ (được gitignore)
│   ├── cluster_aware_movie_recommendation_proposal.md
│   └── project_proposal_movielens.pdf
├── src/                            # Mã nguồn chính của bài tập lớn
│   ├── __init__.py
│   ├── download_data.py            # Tải và giải nén MovieLens 1M
│   ├── split.py                    # Chia train/val/test chung 70/10/20 (seed 42)
│   ├── preprocessing.py            # Đọc dữ liệu, tạo ma trận thể loại
│   ├── clustering.py               # Phân cụm, Hopkins, độ ổn định (ARI), Chi-square, Cramér's V
│   ├── rules.py                    # Khai phá luật kết hợp FP-Growth
│   ├── recsys.py                   # Mô hình Baseline, hàm evaluate() chung và các độ đo
│   ├── mf.py                       # Matrix Factorization và ClusterAwareMF
│   ├── itemcf.py                   # Item-based CF
│   ├── ncf.py                      # Khung Neural CF (PyTorch)
│   ├── tune_mf.py                  # Tinh chỉnh MF trên validation
│   ├── latent_clusters.py          # Cụm ẩn p_u so với cụm thể loại (Cluster-Aware MF, B2, Wilcoxon)
│   ├── generate_v1_extras.py       # Số liệu EDA, tọa độ PCA và luật theo cụm cho API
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
- **Python 3.11** (khuyến nghị quản lý bằng Miniconda/Conda)
- **Node.js** và **npm**
- **Dataset:** MovieLens 1M (tải tự động bằng script có sẵn)

### 2. Cài đặt môi trường Python
Tạo một môi trường Python 3.11 cho dự án bằng Miniconda/Conda hoặc công cụ quản lý môi trường tương đương. Sau đó mở terminal tại thư mục gốc của dự án và cài các thư viện cần thiết:

```bash
pip install -r requirements.txt
python -m src.download_data --dataset ml-1m
```

Nếu không dùng Conda, có thể dùng công cụ quản lý môi trường Python khác, miễn là môi trường đó dùng Python 3.11 và đã cài đủ file `requirements.txt` của dự án.

## Chạy Notebook/Demo

### Bước 1: Huấn luyện và sinh Model Artifacts
Backend cần mô hình máy học đã được huấn luyện để có thể dự đoán. Mở và chạy toàn bộ các cell trong Notebook:

**Thao tác**: Mở các file trong thư mục `notebooks/` (hoặc chạy lệnh `python -m src.train --out models/v1`) bằng VS Code và chọn **Run All** để chạy toàn bộ các cell.

*Quá trình này sẽ phân tích dữ liệu, huấn luyện các mô hình Baseline, Matrix Factorization, Cluster MF và xuất các file cần thiết vào thư mục `models/v1/`.*

### TV4 — Mốc 1: Item-CF và khởi tạo NCF

Dùng split chung `data/processed/{train,val,test}.parquet`. Chỉ chạy
`python -m src.split` nếu chưa có split; giữ nguyên dữ liệu đã chia khi làm thí nghiệm.

Đánh giá riêng Item-CF bằng hàm `evaluate()` chung, thêm `itemcf` vào
`models/v1/metrics.json` và giữ kết quả các mô hình hiện có:

```bash
python -m src.train --itemcf-only --out models/v1
```

Pipeline đầy đủ `python -m src.train --out models/v1` cũng bao gồm Item-CF.
Item-CF fit trên train một lần, đánh giá trên test một lần với `k=10`, loại phim
đã xem trong train và validation. Vì mô hình tất định, cùng kết quả được dùng
cho 3 seed, độ lệch chuẩn bằng 0. Lưu mô hình tại `models/v1/itemcf_model.joblib`
và thời gian fit/đánh giá tại `models/v1/itemcf_timing.json`.

`src/ncf.py` cung cấp Dataset/DataLoader đọc split chung, ánh xạ ID liên tục chỉ
từ train (index 0 dành cho ID chưa biết), embedding 32/64 chiều và MLP 2–3 tầng
với ReLU, Dropout 0.2. Kiểm tra một batch với MSE, Adam và weight decay:

```bash
python -m src.ncf --smoke-test
python -m pytest tests/test_itemcf.py tests/test_train.py tests/test_ncf.py -q
```

NCF mặc định dùng `--device auto`: ưu tiên GPU CUDA, chuyển sang CPU khi CUDA
không khả dụng. Có thể chọn `--device cpu` hoặc `--device cuda:0`;
chọn CUDA tường minh sẽ báo lỗi nếu không khả dụng. Để dùng NVIDIA GPU, cần
driver hoạt động và bản PyTorch hỗ trợ CUDA. Kiểm tra môi trường bằng:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Mốc 1 chỉ khởi tạo và kiểm tra kiến trúc NCF. Huấn luyện đầy đủ, early stopping
trên validation, giao diện gợi ý và checkpoint thuộc mốc 2. MostPop và các cải
tiến B1/B2 thuộc TV1; bảng so sánh và kết luận theo mức hoạt động sẽ chốt khi có
đủ các kết quả đó. Kết quả Item-CF được đọc từ `metrics.json`, không chép số vào
bảng README.

### TV3 — Phân cụm nâng cao (RQ1) và không gian ẩn

`notebooks/02_clustering.ipynb` đọc split chung (`train.parquet`) và dùng đúng nhãn cụm của
pipeline (`models/v1/user_clusters.parquet`), nên chạy sau `python -m src.train --out models/v1`.
Notebook gồm: Hopkins lấy mẫu trên simplex kèm dữ liệu đối chứng xáo cột, lập luận chọn k
(Silhouette, Davies-Bouldin, kích thước cụm, độ ổn định ARI), so sánh K-means / GMM / phân cấp,
Cramér's V cho giới tính, tuổi, nghề nghiệp. Số liệu RQ1 được ghi ra `models/v1/rq1_clustering.json`;
README và báo cáo đọc từ file này, không chép tay.

Phân cụm trên không gian ẩn dùng MF đã tinh chỉnh của TV1:

```bash
python -m src.tune_mf             # TV1: models/v2/global_mf, models/v2/tuning.json
python -m src.latent_clusters     # models/v1/latent_cluster_metrics.json, latent_user_clusters.parquet
```

`src.latent_clusters` so sánh công bằng cụm thể loại và cụm ẩn ($p_u$): mỗi seed một MF toàn cục
(tham số `global_mf.final` trong `tuning.json`), cùng cấu hình cho mọi biến thể, mỗi mô hình theo cụm
dừng sớm trên validation, có MostPop làm mốc; B2 được chấm thêm khi đã có `ClusterPopularityModel` và
`w` đã tinh chỉnh. Kiểm định Wilcoxon ghép cặp theo người dùng cùng phương pháp với `src/significance.py`
(dùng trực tiếp module đó khi đã có trong main); chỉ số theo người dùng lưu ở
`models/v1/latent_per_user_metrics.parquet`. Không có `tuning.json` thì dùng tham số mặc định của
`src/train.py`. Kết quả, tương đồng phim trong không gian $q_i$ (PCA, t-SNE, series) nằm trong
`notebooks/06_latent_space.ipynb`.

Khuyến nghị từ RQ1 cho pipeline: K-means ở k = 5 cần `n_init = 50` để không phụ thuộc seed
(`fit_best_clustering(..., n_init=50)`); nên chạy thêm `python -m src.train --k-clusters 3` làm kiểm tra
độ nhạy cho RQ3 vì k = 3 là lựa chọn bền vững nhất theo các chỉ số dữ liệu.

### Bước 2: Chạy Backend
Mở một cửa sổ Terminal mới:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Backend sẽ khởi chạy tại:
- Kiểm tra trạng thái: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- API Documentation (Swagger): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Bước 3: Chạy Frontend (Next.js)
Mở cửa sổ Terminal thứ 2:

```powershell
cd ui
npm install
npm run dev
```

Nếu PowerShell báo `running scripts is disabled ...` khi chạy `npm`, dùng:

```powershell
cd ui
npm.cmd install
npm.cmd run dev
```

Truy cập ứng dụng tại: **[http://localhost:3000](http://localhost:3000)**

---

## Kết quả thí nghiệm và nhận xét

Bảng số liệu cũ (tính theo cách chia và quy trình đánh giá trước Mốc 0) đã được gỡ bỏ. Theo quy ước nhóm,
mọi số liệu được đọc từ file do script sinh ra, không chép tay vào README:

| Nội dung | File | Sinh bởi |
| :--- | :--- | :--- |
| Độ đo các mô hình gợi ý (trung bình ± độ lệch chuẩn qua 3 seed) | `models/v1/metrics.json` | `python -m src.train` |
| Số liệu RQ1 (Hopkins, chọn k, độ ổn định, Cramér's V) | `models/v1/rq1_clustering.json` | `notebooks/02_clustering.ipynb` |
| Cụm ẩn so với cụm thể loại, kiểm định Wilcoxon | `models/v1/latent_cluster_metrics.json` | `python -m src.latent_clusters` |
| Tinh chỉnh MF trên validation | `models/v2/tuning.json` | `python -m src.tune_mf` |

Bảng tổng hợp cuối (có MostPop, B1, B2 và kiểm định Wilcoxon) sẽ được chốt ở Mốc 3.

### Tóm tắt câu trả lời RQ1 (phân cụm)
- Khán giả **có cấu trúc nhóm theo sở thích thể loại nhưng yếu**: Hopkins tính đúng cách chỉ cao hơn dữ liệu đối chứng một chút, Silhouette dưới 0.25 ở mọi k, các thuật toán phân cụm cho kết quả khá khác nhau. Kết luận "tạo cụm rõ rệt" (Hopkins ≈ 0.93) trước đây là do lấy mẫu sai cách và đã bị bỏ.
- Phần bền vững là vài vùng gu lớn (thiên Action/Sci-Fi/Thriller, thiên Comedy/Romance, thiên Drama, nhóm xem đa dạng). Cụm ngách Horror ở k = 5 rất nhỏ và không bền.
- Liên hệ giữa cụm và giới tính, tuổi, nghề nghiệp có ý nghĩa thống kê nhưng yếu (Cramér's V mức nhỏ); giới tính rõ nhất.
- Chi tiết: `notebooks/02_clustering.ipynb` (RQ1) và `notebooks/06_latent_space.ipynb` (không gian ẩn).

Câu trả lời RQ2, RQ3 và "nhóm nào được lợi nhất" được cập nhật theo kết quả mới của TV5 và TV1.
