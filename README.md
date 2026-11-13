# movieseg - Hệ thống phân tích khán giả và gợi ý phim trên MovieLens

movieseg là dự án nghiên cứu và mô phỏng hệ thống gợi ý phim nhận biết phân khúc khán giả (Cluster-Aware Movie Recommendation) trên tập dữ liệu MovieLens 1M. Hệ thống kết hợp ba kỹ thuật nền tảng của khai phá dữ liệu và học máy: **phân khúc khán giả (Clustering)**, **khai phá luật kết hợp (Association Rules)** và **phân rã ma trận (Matrix Factorization)**.

Dự án tập trung giải quyết câu hỏi nghiên cứu cốt lõi:
> **Phân cụm người dùng trước rồi gợi ý trong từng cụm có tốt hơn gợi ý trên toàn bộ dữ liệu không, và nhóm người xem nào được lợi nhất?**

---

## Tính năng chính

- **Phân tích khám phá dữ liệu (EDA):** Đánh giá độ thưa của ma trận tương tác (> 95%), phân tích phân phối điểm số, hiệu ứng đuôi dài (long-tail items) và kiểm định mối liên hệ giữa các thuộc tính nhân khẩu học với thể loại phim ưa thích.
- **Phân khúc khán giả theo sở thích thể loại (RQ1):**
  - Trích xuất vector sở thích thể loại trên tập huấn luyện nhằm triệt tiêu hoàn toàn rò rỉ dữ liệu (data leakage).
  - Kiểm định tính khả phân cụm qua thống kê Hopkins ($H \approx 0.73$).
  - Tối ưu hóa số cụm $k$ bằng phương pháp Elbow và hệ số Silhouette.
  - Hồ sơ hóa đặc trưng các cụm và kiểm định mối liên hệ nhân khẩu học (độ tuổi, giới tính) bằng kiểm định Chi-square ($p < 0.001$).
- **Khai phá luật kết hợp hành vi xem phim (RQ2):**
  - Khai phá tập mục phổ biến và luật kết hợp bằng thuật toán FP-Growth trên các đánh giá tích cực ($\ge 4.0$).
  - Đối chiếu tập luật toàn cục với tập luật độc lập trong từng phân khúc khán giả nhằm làm nổi bật các mối tương quan thể loại và phim ngách.
  - Tra cứu luật liên kết theo từng bộ phim cụ thể với bộ lọc độ nâng (Lift).
- **Hệ thống gợi ý nhận biết cụm (RQ3):**
  - Xây dựng mô hình đường cơ sở Baseline kết hợp độ lệch người dùng và độ lệch phim (User/Item Bias).
  - Cài đặt mô hình Matrix Factorization tối ưu bằng SGD với hàm mất mát có điều chuẩn $L_2$.
  - Phát triển mô hình `ClusterAwareMF` kết hợp giữa gợi ý nội cụm và dự phòng toàn cục.
  - Đánh giá đa chiều trên tập kiểm thử độc lập: RMSE, MAE, Precision@10, NDCG@10 và độ phủ danh mục (Catalog Coverage).
- **Phân cụm trên không gian tiềm ẩn và xử lý người dùng mới (Cold-Start):**
  - Trích xuất vector ẩn $p_u$ từ Matrix Factorization để phân cụm và trực quan hóa qua PCA.
  - Cơ chế suy luận phân khúc tức thì cho người dùng mới dựa trên một vài phim yêu thích ban đầu.
- **Dịch vụ API tốc độ cao:** Xây dựng bằng FastAPI, phục vụ nạp artifacts, tra cứu cụm, gợi ý Top-k, xử lý cold-start và truy vấn luật kết hợp.
- **Bộ kiểm thử tự động toàn diện:** 20 test cases tự động bằng pytest kiểm tra tính đúng đắn của toàn bộ các module và endpoints.

---

## Cấu trúc dự án

Dự án được tổ chức theo cấu trúc module hóa chuẩn trong kỹ thuật dữ liệu và học máy:

```text
movieseg/
├── api/
│   └── main.py                     # Dịch vụ FastAPI phục vụ gợi ý, phân cụm và luật
├── data/
│   ├── raw/                        # Chứa dữ liệu thô MovieLens 1M (users.dat, movies.dat, ratings.dat)
│   └── processed/                  # Dữ liệu trung gian sau tiền xử lý
├── models/
│   └── v1/                         # Artifacts xuất bản (mô hình .joblib, metadata .parquet, metrics.json)
├── notebooks/
│   ├── 01_eda.ipynb                # Phân tích khám phá dữ liệu và độ thưa ma trận
│   ├── 02_clustering.ipynb         # Phân khúc khán giả và kiểm định nhân khẩu học (RQ1)
│   ├── 03_association_rules.ipynb  # Khai phá luật kết hợp toàn cục và theo cụm (RQ2)
│   ├── 04_recommender_models.ipynb # Xây dựng và đánh giá Baseline, Global MF, Cluster MF (RQ3)
│   └── 05_evaluation_and_insights.ipynb # Không gian tiềm ẩn, cold-start và kết luận tổng thể
├── references/                     # Đề xuất dự án và tài liệu đặc tả nội bộ (được gitignore)
│   ├── cluster_aware_movie_recommendation_proposal.md
│   └── project_proposal_movielens.pdf
├── src/                            # Mã nguồn logic cốt lõi
│   ├── __init__.py
│   ├── download_data.py            # Tải và trích xuất dữ liệu MovieLens 1M
│   ├── preprocessing.py            # Tiền xử lý, chia train/test chống rò rỉ, trích xuất ma trận thể loại
│   ├── clustering.py               # Thống kê Hopkins, Elbow, Silhouette, K-Means, GMM, Chi-square
│   ├── rules.py                    # Khai phá luật kết hợp với FP-Growth
│   ├── recsys.py                   # Mô hình Baseline và hệ thống độ đo (RMSE, MAE, NDCG@10, Coverage)
│   ├── mf.py                       # Matrix Factorization và ClusterAwareMF
│   └── train.py                    # Pipeline huấn luyện offline xuất bản artifacts
├── tests/                          # Bộ kiểm thử tự động (20 tests)
│   ├── test_api.py
│   ├── test_clustering.py
│   ├── test_mf.py
│   ├── test_preprocessing.py
│   └── test_rules.py
├── ui/                             # Giao diện web mô phỏng (Next.js)
├── .gitignore                      # Cấu hình loại trừ dữ liệu lớn và file tạm
├── LICENSE                         # Giấy phép mã nguồn mở MIT
├── README.md                       # Tài liệu hướng dẫn dự án
└── requirements.txt                # Danh sách thư viện phụ thuộc Python
```

---

## Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
- **Hệ điều hành:** Windows, Linux hoặc macOS
- **Python:** Phiên bản 3.10 hoặc 3.11
- **Node.js:** Phiên bản LTS 18+ (khi chạy giao diện web trong thư mục `ui/`)
- **Bộ nhớ RAM:** Tối thiểu 4 GB

### 2. Cài đặt môi trường Python
Tạo môi trường ảo và cài đặt các thư viện phụ thuộc:

```bash
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Kích hoạt môi trường (Linux/macOS)
# source .venv/bin/activate

# Cài đặt thư viện phụ thuộc
pip install -r requirements.txt
```

### 3. Tải bộ dữ liệu MovieLens 1M
Dự án tích hợp sẵn script tự động tải và giải nén bộ dữ liệu MovieLens 1M vào thư mục `data/raw/ml-1m/`:

```bash
python -m src.download_data --dataset ml-1m
```

---

## Chạy thực nghiệm và vận hành hệ thống

### Bước 1: Khám phá và thực nghiệm qua Jupyter Notebook
Toàn bộ các bước nghiên cứu, vẽ biểu đồ và phân tích chuyên sâu được trình bày tuần tự trong 5 notebook đã được thực thi đầy đủ kết quả:

1. `notebooks/01_eda.ipynb`: Đánh giá tổng quan phân phối điểm và hành vi tương tác.
2. `notebooks/02_clustering.ipynb`: Thử nghiệm số cụm tối ưu, trực quan hóa PCA và phân tích nhân khẩu học.
3. `notebooks/03_association_rules.ipynb`: Khai phá và so sánh các tập luật kết hợp.
4. `notebooks/04_recommender_models.ipynb`: Huấn luyện các mô hình gợi ý và đo đạc chỉ số xếp hạng.
5. `notebooks/05_evaluation_and_insights.ipynb`: Đánh giá không gian biểu diễn tiềm ẩn và kịch bản người dùng mới.

Bạn có thể mở và xem trực tiếp các file này bằng VS Code hoặc khởi động JupyterLab:

```bash
jupyter lab notebooks/
```

### Bước 2: Huấn luyện offline và xuất bản Artifacts
Để chạy toàn bộ pipeline huấn luyện từ dòng lệnh và xuất các file mô hình vào `models/v1/`:

```bash
python -m src.train --out models/v1
```

Quá trình này sẽ tạo ra:
- `models/v1/baseline_model.joblib`: Mô hình Baseline đã huấn luyện.
- `models/v1/global_mf.joblib`: Mô hình Matrix Factorization toàn cục.
- `models/v1/cluster_mf.joblib`: Mô hình Cluster-Aware MF.
- `models/v1/cluster_model.joblib`: Mô hình phân cụm K-Means.
- `models/v1/cluster_profiles.parquet` và `user_clusters.parquet`: Bảng đặc trưng phân khúc.
- `models/v1/movies_meta.parquet` và `users_meta.parquet`: Bảng tra cứu thông tin phim và người dùng.
- `models/v1/metrics.json`: Bảng tổng hợp các chỉ số thực nghiệm.

### Bước 3: Khởi chạy Backend API
Khởi chạy dịch vụ FastAPI để phục vụ mô hình:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Dịch vụ backend cung cấp các giao diện:
- Kiểm tra sức khỏe hệ thống: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Bảng tài liệu API trực quan (Swagger UI): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Bảng chỉ số thực nghiệm: [http://127.0.0.1:8000/models/metrics](http://127.0.0.1:8000/models/metrics)

Các endpoint chính:
- `GET /users/{user_id}/cluster`: Lấy thông tin phân cụm và nhân khẩu học của người dùng.
- `GET /users/{user_id}/recommendations?k=10&model=cluster`: Gợi ý Top-10 phim cho người dùng theo mô hình chỉ định (`cluster`, `mf`, `baseline`).
- `POST /recommend/cold-start`: Tiếp nhận danh sách phim yêu thích của người dùng mới, suy luận phân khúc khán giả và trả về danh sách gợi ý tương ứng.
- `GET /rules?movie_id=260&min_lift=1.2`: Tra cứu các luật kết hợp liên quan đến một bộ phim cụ thể.

### Bước 4: Chạy kiểm thử tự động
Để kiểm tra tính toàn vẹn của mã nguồn và API:

```bash
python -m pytest tests/
```

Toàn bộ 20 bài kiểm thử đơn vị và tích hợp sẽ được thực thi tự động.

---

## Tóm tắt kết quả nghiên cứu

| Tiêu chí đánh giá | Baseline | Global MF | Cluster-Aware MF | Nhận xét |
| :--- | :---: | :---: | :---: | :--- |
| **RMSE (Sai số dự đoán)** | 1.0152 | 1.0217 | 1.0436 | Global MF tối ưu hóa trực tiếp hàm mục tiêu toàn cục |
| **MAE (Sai số tuyệt đối)** | 0.8238 | 0.8280 | 0.8523 | Sự chênh lệch giữa các phương pháp là không đáng kể |
| **Precision@10 (Độ chính xác Top-10)** | 0.0050 | 0.0035 | 0.0055 | Cluster-Aware MF đạt độ chính xác danh sách cao hơn |
| **NDCG@10 (Chất lượng thứ hạng)** | 0.0177 | 0.0153 | 0.0195 | Cluster-Aware MF xếp các phim phù hợp lên vị trí đầu tốt hơn |
| **Catalog Coverage@10 (Độ phủ)** | 0.26% | 0.59% | **2.03%** | Cluster-Aware MF tăng độ phủ danh mục gấp hơn 3.4 lần so với Global MF |

### Kết luận cho câu hỏi nghiên cứu cốt lõi
1. **Gợi ý theo cụm có tốt hơn gợi ý toàn cục không?**  
   Về mặt đo lường sai số điểm số (RMSE/MAE), gợi ý theo cụm không vượt trội mô hình toàn cục. Tuy nhiên, về chất lượng danh sách đề xuất thực tế (Top-k Ranking), **gợi ý theo cụm vượt trội rõ rệt về độ đa dạng và độ phủ danh mục**, giải quyết hiệu quả hiện tượng thiên vị phim bom tấn (popularity bias).
2. **Nhóm khán giả nào hưởng lợi nhiều nhất?**  
   - Khán giả có gu điện ảnh chuyên biệt (phim tài liệu, phim nghệ thuật, phim kinh dị) được phục vụ chính xác hơn khi mô hình học trong cụm không bị áp đảo bởi số đông.
   - Người dùng mới (Cold-Start) nhận được danh sách phim cá nhân hóa theo gu ngay sau khi lựa chọn 2-3 bộ phim yêu thích đầu tiên.
