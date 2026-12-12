# MovieSeg
<p align="center">
  <img src="ui/src/app/icon.svg" alt="MovieSeg Logo" width="120">
</p>

**MovieSeg** là hệ thống phân tích khán giả và gợi ý phim trên tập dữ liệu **MovieLens 1M** cho bài tập lớn môn **Khai phá và phân tích dữ liệu** (*Cluster-Aware Movie Recommendation on MovieLens*). Hệ thống được xây dựng theo kiến trúc Client-Server, kết hợp phân cụm người xem **K-Means**, khai phá luật kết hợp **FP-Growth** và các mô hình gợi ý từ **Matrix Factorization** đến **Neural Collaborative Filtering (PyTorch)** qua giao diện web trực quan và API tốc độ cao.

> **Câu hỏi nghiên cứu trung tâm:** Phân cụm người dùng có giúp gợi ý phim tốt hơn không, nên dùng cụm theo cách nào (tách riêng từng cụm hay làm tín hiệu bổ sung), và nhóm người xem nào được lợi nhất?

## Tính năng chính

- **Khám phá dữ liệu (EDA)**: Thống kê tập **MovieLens 1M** (`1,000,209` lượt đánh giá, `6,040` người dùng, `3,883` phim thuộc `18` thể loại), phân phối điểm 1–5 sao, top thể loại, hiện tượng long-tail, chỉ số Hopkins và kiểm định Chi-square theo nhân khẩu học.
- **Phân khúc khán giả (RQ1)**: Phân cụm người xem theo vector sở thích thể loại chuẩn hóa L1 trên tập huấn luyện, đối chiếu K-Means / GMM / Agglomerative, trực quan hóa không gian PCA 2D tương tác theo từng cụm.
- **Luật kết hợp FP-Growth (RQ2)**: Khai phá tập phim thường cùng nhận đánh giá tích cực (`>= 4.0` sao) trên toàn bộ dữ liệu và riêng từng cụm, hỗ trợ tra cứu theo cụm, mã phim, ngưỡng `Lift` và `Support`.
- **Gợi ý phim cho người dùng mới, hiện có và phim Việt / chiếu rạp (TMDB)**: Hỗ trợ **Cold-Start** (`/recommend/cold-start` dùng heuristic mở rộng kết hợp vector thể loại, phân cụm, MF tiềm ẩn, luật kết hợp, Kids Guard và MMR trên MovieLens; riêng thực nghiệm H5 offline đánh giá chuẩn hóa cho MovieLens-only), tra cứu người dùng hiện có (loại bỏ phim đã đánh giá trong train + val), hiển thị poster TMDB, lý do giải thích minh bạch theo từng mô hình, nút **Xem thêm 10 phim** và khối **Phim Việt và phim chiếu rạp theo phân khúc** (`/recommend/new-releases` dùng embedding ngữ nghĩa đa ngôn ngữ + MMR trên `vn_movies.json`, lọc `Tất cả · Đang chiếu · Sắp chiếu · Phim Việt`) chạy 100% offline.
- **So sánh thực nghiệm 8 mô hình (RQ3)**: Đánh giá thống nhất `Baseline`, `MostPop`, `Item-CF`, `Global MF`, `Cluster-Aware MF`, `ClusterBias MF`, `ClusterPop` và `NCF (PyTorch)` qua 3 seed độc lập với đầy đủ `RMSE`, `MAE`, `P@10`, `R@10`, `NDCG@10`, `Coverage`, `Diversity`, `Novelty`.
- **Giao diện Light / Dark mode**: Thiết kế phẳng gọn nhẹ, hỗ trợ chuyển đổi sáng/tối và đồng bộ trực tiếp với số liệu từ `models/artifacts/`.

## Cấu trúc dự án

Dự án bao gồm 3 phần chính:
1. **Pipeline & Notebooks (`src/`, `notebooks/`)**: Tiền xử lý dữ liệu, chia tập `train/val/test` cố định (seed 42), huấn luyện 8 mô hình, khai phá luật FP-Growth và xuất bảng kết quả thực nghiệm vào `models/artifacts/` và `results/`.
2. **Backend API (`api/`)**: Xây dựng bằng FastAPI, cung cấp API tra cứu EDA, phân cụm, luật kết hợp, gợi ý cá nhân hóa, cold-start và bảng chỉ số đánh giá.
3. **Frontend App (`ui/`)**: Giao diện web Next.js 5 tab, trực quan hóa biểu đồ Recharts, PCA 2D và hiển thị poster phim TMDB.

```text
movieseg/
├── api/                              # FastAPI backend server
│   ├── config.json                   # Cấu hình thư mục artifacts
│   └── main.py                       # Entry point API
├── ui/                               # Next.js web application (5 tab)
│   ├── src/
│   │   ├── app/
│   │   │   ├── icon.svg              # Logo & favicon MovieSeg
│   │   │   ├── globals.css           # Bảng màu Light / Dark mode
│   │   │   ├── layout.tsx            # Font Inter + JetBrains Mono (Vietnamese)
│   │   │   └── page.tsx              # Giao diện chính 5 tab
│   │   └── components/
│   │       ├── BrandLogo.tsx         # Biểu tượng kính lúp soi khung phim 35mm
│   │       └── MoviePoster.tsx       # Hiển thị poster TMDB + fallback
│   └── package.json
├── notebooks/                        # 6 notebook phân tích & báo cáo
│   ├── 01_eda.ipynb
│   ├── 02_clustering.ipynb
│   ├── 03_association_rules.ipynb
│   ├── 04_recommender_models.ipynb
│   ├── 05_evaluation_and_insights.ipynb
│   └── 06_latent_space.ipynb
├── src/                              # Mã nguồn pipeline ML & đánh giá
│   ├── download_data.py              # Tải MovieLens 1M
│   ├── split.py                      # Chia tập 70/10/20 (seed 42)
│   ├── preprocessing.py              # Vector sở thích thể loại (L1)
│   ├── clustering.py                 # K-Means, GMM, Agglomerative, Hopkins, ARI
│   ├── rules.py                      # Luật kết hợp FP-Growth toàn cục & theo cụm
│   ├── recsys.py                     # Khung đánh giá 8 chỉ số & 3 seed
│   ├── mf.py                         # Global MF, Cluster-Aware MF, ClusterBias MF
│   ├── itemcf.py                     # Item-based Collaborative Filtering
│   ├── ncf.py                        # Neural Collaborative Filtering (PyTorch)
│   ├── tune_mf.py                    # Tinh chỉnh siêu tham số MF trên validation
│   ├── tune_cluster.py               # Tinh chỉnh tham số theo cụm
│   ├── rq3_tables.py                 # Xuất bảng đối chứng theo cụm & mức độ hoạt động
│   ├── cold_start.py                 # Thí nghiệm Cold-Start người dùng mới (H5)
│   ├── new_movies.py                 # Thí nghiệm phim mới ra rạp năm 2000 (H4)
│   ├── latent_clusters.py            # Phân cụm không gian ẩn p_u & tương đồng q_i
│   ├── train.py                      # Pipeline huấn luyện tổng
│   ├── generate_v1_extras.py         # Sinh eda_stats.json, pca_sample.parquet
│   ├── fetch_posters.py              # Lấy URL poster phim từ TMDB API
│   ├── fetch_tmdb.py                 # Lấy bản chụp phim Việt & chiếu rạp VN từ TMDB
│   ├── build_embeddings.py           # Embedding ngữ nghĩa đa ngôn ngữ cho kho TMDB (offline, tùy chọn)
│   ├── rerank.py                     # MMR re-ranking (mmr_lambda) và khóa series
│   └── check_genre_mapping.py        # Kiểm tra ánh xạ thể loại TMDB -> MovieLens
├── data/                             # Dataset MovieLens 1M (raw & processed)
├── models/
│   └── artifacts/                    # Artifacts mô hình đã huấn luyện sẵn (commit kèm repo)
├── results/                          # Bảng kết quả thực nghiệm (.csv, .json)
├── tests/                            # Bộ kiểm thử pytest (198 test)
├── run_all.ps1                       # Script khởi chạy nhanh Backend + Frontend
├── requirements.txt
├── requirements-embed.txt            # Chỉ cần khi tạo lại embedding TMDB
└── README.md
```

## Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
- **Python 3.11** (khuyến nghị quản lý bằng Miniconda/Conda hoặc venv)
- **Node.js LTS** và **npm**
- GPU CUDA (tùy chọn, giúp huấn luyện `NCF` nhanh hơn; tự động fallback sang CPU nếu không có GPU)

### 2. Chạy nhanh không cần train lại (khuyến nghị trên Windows)
Repository đã đóng gói và commit sẵn các file mô hình trong `models/artifacts/`, nên team và người dùng chỉ cần cài đặt thư viện (`pip install -r requirements.txt`) và chạy ngay cả Backend (`:8000`) lẫn Frontend (`:3000`) bằng một lệnh trên PowerShell (vượt lỗi chặn script mặc định của Windows):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

Sau khi hai dịch vụ khởi chạy, mở trình duyệt tại **[http://localhost:3000](http://localhost:3000)**.

## Cài đặt & Huấn luyện lại từ đầu (tùy chọn)

### Bước 1: Cài thư viện, tải MovieLens 1M và chia tập dữ liệu
Mở terminal tại thư mục gốc của dự án:

```powershell
pip install -r requirements.txt
python -m src.download_data --dataset ml-1m
python -m src.split
```

*Lưu ý: Chỉ cần chạy `python -m src.split` một lần để tạo bộ chia dùng chung `data/processed/{train,val,test}.parquet` (70% huấn luyện, 10% kiểm định, 20% kiểm thử, seed 42).*

### Bước 2: Huấn luyện và sinh Model Artifacts (`models/artifacts/`)
Nếu muốn tự huấn luyện lại toàn bộ mô hình và ghi đè vào `models/artifacts/`, chạy đầy đủ pipeline sau:

```powershell
python -m src.tune_mf --out models/artifacts
python -m src.tune_cluster --out models/artifacts
python -m src.train --out models/artifacts --mf-config models/artifacts/tuning.json
python -m src.ncf --train --out models/artifacts --device auto
python -m src.rq3_tables --model-dir models/artifacts --out results
python -m src.cold_start --out results
python -m src.new_movies --out results
python -m src.generate_v1_extras --out models/artifacts
```

*(Tùy chọn) Lấy thêm poster phim thật từ TMDB (tham khảo `.env.example`, tạo file `.env` — đã được `.gitignore` bỏ qua — hoặc đặt biến môi trường `TMDB_READ_TOKEN` / `TMDB_API_KEY`):*

```powershell
$env:TMDB_READ_TOKEN="your_tmdb_read_token"
python -m src.fetch_posters --out models/artifacts
```

#### Tạo lại embedding (tùy chọn)

Kho phim TMDB đã có sẵn embedding ngữ nghĩa đa ngôn ngữ (`models/artifacts/vn_embeddings.npy` cùng `vn_embeddings_meta.json`, model `intfloat/multilingual-e5-small`, 384 chiều). API dùng chúng cho MMR khối TMDB và cho điểm cá nhân hóa của `/recommend/new-releases`, và chỉ đọc chúng bằng NumPy. Lúc nạp, API trừ vector trung bình của toàn kho rồi chuẩn hóa lại (`e' = normalize(e − μ)`), vì cosine thô của E5 dồn quanh 0,8. Khi chọn nhiều phim (kể cả trộn MovieLens + TMDB), API trộn `0.55 · cos_mean + 0.45 · cos_max` và chuẩn hóa min-max trên toàn bộ phim TMDB chưa chọn trước khi lọc danh mục (`all / now_showing / coming_soon / vn`). `/health` báo `"centered": true`.

**Chạy demo không cần cài các thư viện dưới đây.** Nếu thiếu hai file trên, hoặc file meta không khớp `vn_movies.json`, API tự quay về độ tương đồng TF-IDF.

Chỉ khi cập nhật `vn_movies.json` mới cần tạo lại embedding (chạy trên CPU, khoảng 2,5 phút; model khoảng 0,5 GB được tải vào `HF_HOME`):

```powershell
pip install -r requirements-embed.txt
$env:HF_HOME = "D:\hf_cache"
python -m src.build_embeddings
```

Nếu model mặc định lỗi, dùng model dự phòng: `python -m src.build_embeddings --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

Chạy bộ kiểm thử tự động để xác nhận toàn bộ pipeline:

```powershell
python -m pytest -q
```

### Bước 3: Chạy thủ công Backend & Frontend (2 cửa sổ Terminal)

**Terminal 1: Backend (FastAPI tại thư mục gốc `movieseg/`)**

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Kiểm tra trạng thái: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- API Documentation (Swagger): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**Terminal 2: Frontend (Next.js, chạy tại thư mục `ui/`)**

Trên Windows PowerShell, dùng `npm.cmd` để không bị lỗi chính sách `ExecutionPolicy` (`running scripts is disabled`):

```powershell
cd ui
npm.cmd install
npm.cmd run dev
```

*(Nếu chạy trên Command Prompt / Git Bash có thể dùng `npm install` và `npm run dev` bình thường.)*

Truy cập ứng dụng tại: **[http://localhost:3000](http://localhost:3000)**

## Chạy Demo

Giao diện web được chia thành 5 khu vực chức năng (hỗ trợ chuyển đổi **Light / Dark mode** ở góc trên bên phải):

1. **Khám phá dữ liệu**:
   - Xem tổng quan số lượng đánh giá, người dùng, danh mục phim và độ thưa ma trận.
   - Quan sát biểu đồ phân phối điểm 1–5 sao, top 8 thể loại, top phim được đánh giá nhiều nhất (phân bố lệch phải long-tail), tỷ lệ giới tính, chỉ số Hopkins và kiểm định Chi-square (kèm phần giải thích chi tiết đóng gọn).
2. **Phân khúc khán giả**:
   - Xem bảng 5 cụm K-Means với số lượng và tỷ lệ người dùng.
   - Tương tác với biểu đồ phân tán **PCA 2D**: bấm lọc từng cụm và ghim hoặc di chuột lên từng điểm để xem thông tin hồ sơ người xem.
3. **Luật kết hợp**:
   - Tra cứu luật FP-Growth trên toàn tập hoặc riêng từng cụm khán giả.
   - Lọc theo mã phim, ngưỡng `Lift` tối thiểu và `Support` tối thiểu.
4. **Gợi ý phim**:
   - **Người dùng mới**: Tìm và thêm các bộ phim yêu thích (MovieLens, phim Việt hoặc phim chiếu rạp TMDB), chỉnh **Độ đa dạng kết quả (MMR)**, chọn mô hình đề xuất và bấm **"Nhận gợi ý phim"** để xem cụm dự đoán, điểm sao, poster TMDB, lý do đề xuất và bấm **"Xem thêm 10 phim"** nếu muốn mở rộng danh sách.
   - **Người dùng hiện có**: Nhập mã người dùng (`1`–`6,040`) hoặc chọn người dùng mẫu (`#1`, `#10`, `#42`, `#100`, `#500`), chỉnh **Độ đa dạng kết quả (MMR)**, đổi mô hình (`Cluster-Aware MF`, `Global MF`, `Item-CF`, `NCF`, `Baseline`) và bấm **"Xem thêm 10 phim"** nếu muốn mở rộng danh sách.
5. **So sánh mô hình**:
   - Đối chiếu 8 mô hình qua 3 thẻ chỉ số nổi bật (`RMSE thấp nhất`, `NDCG@10 cao nhất`, `Độ bao phủ cao nhất`), 3 biểu đồ cột đồng bộ màu theo mô hình và bảng số liệu `trung bình ± độ lệch chuẩn` tô nổi bật giá trị tốt nhất theo từng cột.

## Nguồn dữ liệu & Bản quyền

- **MovieLens 1M:** Tập dữ liệu tương tác và thông tin phim/người dùng từ GroupLens Research.
- **TMDB API (Poster phim):**
  <p align="left">
    <a href="https://www.themoviedb.org/"><img src="ui/public/tmdb-logo.svg" alt="TMDB Logo" width="72"></a>
  </p>
  This product uses the TMDB API but is not endorsed or certified by TMDB.

*Lưu ý cho thành viên nhóm: không commit API key/token lên repository (dùng file `.env` dựa trên `.env.example`) và không lưu trữ cache dữ liệu TMDB vượt quá 6 tháng theo điều khoản API của TMDB.*
