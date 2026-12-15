# MovieSeg
<p align="center">
  <img src="ui/src/app/icon.svg" alt="MovieSeg Logo" width="120">
</p>

**MovieSeg** là hệ thống phân tích khán giả và gợi ý phim trên **MovieLens 1M** cho bài tập lớn môn **Khai phá và phân tích dữ liệu** (*Cluster-Aware Movie Recommendation*). Dự án kết hợp **K-Means**, luật kết hợp **FP-Growth** và 8 mô hình gợi ý từ **Matrix Factorization** đến **NCF (PyTorch)** qua API FastAPI và giao diện web Next.js.

> **Câu hỏi nghiên cứu:** Phân cụm người dùng có cải thiện chất lượng gợi ý không, nên dùng cụm theo cách nào (tách mô hình riêng hay làm tín hiệu bổ sung), và nhóm khán giả nào được lợi nhất?

## Tính năng chính

- **Khám phá dữ liệu (EDA)**: Thống kê **MovieLens 1M** (`1,000,209` đánh giá, `6,040` người dùng, `3,883` phim, `18` thể loại), phân phối sao, top thể loại, long-tail, chỉ số Hopkins và kiểm định Chi-square theo nhân khẩu học.
- **Phân khúc khán giả (RQ1)**: Phân cụm trên vector thể loại chuẩn hóa L1 (tập train), đối chiếu K-Means / GMM / Agglomerative và trực quan hóa **PCA 2D**.
- **Luật kết hợp FP-Growth (RQ2)**: Khai phá cặp phim và thể loại cùng được thích (`>= 4.0` sao) trên toàn tập và từng cụm; lọc theo cụm, mã phim, `Lift` và `Support`.
- **Gợi ý phim (MovieLens + TMDB)**:
  - **Cold-Start**: Kết hợp vector thể loại, cụm khán giả, MF tiềm ẩn, luật kết hợp, Kids Guard và MMR (`mmr_lambda`).
  - **Người dùng hiện có**: Loại phim đã chấm (`train + val`), hỗ trợ chuyển mô hình, giải thích lý do và phân trang *Xem thêm 10 phim*.
  - **Phim Việt & chiếu rạp TMDB**: Gợi ý offline trên `vn_movies.json` bằng embedding ngữ nghĩa đa ngôn ngữ (`vn_embeddings.npy`) + MMR, lọc `Tất cả · Đang chiếu · Sắp chiếu · Phim Việt`.
- **So sánh 8 mô hình (RQ3)**: Đánh giá `Baseline`, `MostPop`, `Item-CF`, `Global MF`, `Cluster-Aware MF`, `ClusterBias MF`, `ClusterPop` và `NCF (PyTorch)` qua 3 seed (`RMSE`, `MAE`, `P@10`, `R@10`, `NDCG@10`, `Coverage`, `Diversity`, `Novelty`).
- **Light / Dark mode**: Giao diện đồng bộ trực tiếp với `models/artifacts/`.

## Cấu trúc dự án

1. **Pipeline & Notebooks (`src/`, `notebooks/`)**: Chia tập `train/val/test` (seed 42), huấn luyện mô hình, khai phá luật và xuất kết quả vào `models/artifacts/` và `results/`.
2. **Backend API (`api/`)**: FastAPI phục vụ EDA, phân cụm, luật kết hợp, gợi ý và bảng chỉ số.
3. **Frontend (`ui/`)**: Next.js 5 tab, biểu đồ Recharts và poster TMDB.

```text
movieseg/
├── api/
│   ├── config.json                  # Đường dẫn artifacts
│   └── main.py                      # Entry point FastAPI
├── ui/src/
│   ├── app/                         # icon.svg, globals.css, layout.tsx, page.tsx
│   └── components/                  # BrandLogo.tsx, MoviePoster.tsx
├── notebooks/                       # 01_eda .. 06_latent_space
├── src/
│   ├── download_data.py             # Tải MovieLens 1M
│   ├── split.py                     # Chia train/val/test 70/10/20 (seed 42)
│   ├── preprocessing.py             # Vector thể loại L1
│   ├── clustering.py                # K-Means, GMM, Agglomerative, Hopkins, ARI
│   ├── rules.py                     # FP-Growth toàn cục & theo cụm
│   ├── recsys.py                    # 8 chỉ số đánh giá (3 seed)
│   ├── mf.py / itemcf.py / ncf.py   # MF, Item-CF, NCF (PyTorch)
│   ├── tune_mf.py / tune_cluster.py # Tinh chỉnh siêu tham số trên validation
│   ├── rq3_tables.py                # Bảng đối chứng theo cụm & mức hoạt động
│   ├── cold_start.py / new_movies.py# Thí nghiệm H5 (cold-start) & H4 (phim mới)
│   ├── latent_clusters.py           # Phân cụm không gian ẩn p_u & q_i
│   ├── train.py / generate_v1_extras.py
│   ├── fetch_posters.py / fetch_tmdb.py
│   ├── build_embeddings.py          # Embedding ngữ nghĩa TMDB (tùy chọn)
│   ├── rerank.py                    # MMR re-ranking & khóa series
│   └── check_genre_mapping.py       # Kiểm tra ánh xạ thể loại TMDB -> MovieLens
├── docs/                            # Kịch bản demo & biên bản QA
├── models/artifacts/                # Artifacts đã huấn luyện sẵn
├── results/                         # Kết quả thực nghiệm (.csv, .json)
├── tests/                           # Bộ kiểm thử pytest (198 test)
├── run_all.ps1                      # Script chạy nhanh Backend + Frontend
├── requirements.txt
└── requirements-embed.txt           # Tùy chọn: tạo lại embedding TMDB
```

## Hướng dẫn cài đặt & chạy nhanh

**Yêu cầu:** Python 3.11, Node.js LTS + npm (CUDA tùy chọn cho `NCF`).

Repo đã kèm sẵn `models/artifacts/`. Để chạy ngay demo (`:8000` và `:3000`) trên Windows:

```powershell
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

Truy cập **[http://localhost:3000](http://localhost:3000)**.

### Chạy thủ công (2 Terminal)

**Backend (`movieseg/`):**
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) · Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**Frontend (`ui/`):** *(trên PowerShell dùng `npm.cmd` để tránh chặn `ExecutionPolicy`)*
```powershell
cd ui
npm.cmd install
npm.cmd run dev
```

## Huấn luyện lại từ đầu (tùy chọn)

### 1. Chuẩn bị dữ liệu & huấn luyện pipeline
```powershell
python -m src.download_data --dataset ml-1m
python -m src.split
python -m src.tune_mf --out models/artifacts
python -m src.tune_cluster --out models/artifacts
python -m src.train --out models/artifacts --mf-config models/artifacts/tuning.json
python -m src.ncf --train --out models/artifacts --device auto
python -m src.rq3_tables --model-dir models/artifacts --out results
python -m src.cold_start --out results
python -m src.new_movies --out results
python -m src.generate_v1_extras --out models/artifacts
```

### 2. Cập nhật poster & embedding TMDB (tùy chọn)
Tạo `.env` từ `.env.example` và điền `TMDB_READ_TOKEN`:
```powershell
$env:TMDB_READ_TOKEN="your_tmdb_read_token"
python -m src.fetch_posters --out models/artifacts
```

Kho TMDB đã có sẵn `models/artifacts/vn_embeddings.npy` (`intfloat/multilingual-e5-small`, tự fallback sang TF-IDF nếu thiếu). Chỉ cài `requirements-embed.txt` khi cập nhật `vn_movies.json`:
```powershell
pip install -r requirements-embed.txt
$env:HF_HOME = "D:\hf_cache"
python -m src.build_embeddings
```
Model dự phòng nếu cần: `python -m src.build_embeddings --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

### 3. Kiểm thử
```powershell
python -m pytest -q
```

## Giao diện Demo (5 Tab)

1. **Khám phá dữ liệu**: KPI tổng quan, phân phối sao, top thể loại, long-tail, giới tính, Hopkins và Chi-square.
2. **Phân khúc khán giả**: Bảng 5 cụm K-Means và scatter **PCA 2D** lọc/ghim theo cụm.
3. **Luật kết hợp**: Tra cứu luật FP-Growth theo cụm, mã phim, `Lift` và `Support`.
4. **Gợi ý phim**: Thử **Người dùng mới** (chọn phim MovieLens/TMDB) hoặc **Người dùng hiện có** (`#1`–`#6040`), chỉnh `MMR`, đổi mô hình và bấm *Xem thêm 10 phim*.
5. **So sánh mô hình**: KPI nổi bật, biểu đồ đối chiếu và bảng `mean ± std` của 8 mô hình.

## Nguồn dữ liệu & Bản quyền

- **MovieLens 1M:** GroupLens Research.
- **TMDB API:**
  <p align="left">
    <a href="https://www.themoviedb.org/"><img src="ui/public/tmdb-logo.svg" alt="TMDB Logo" width="72"></a>
  </p>
  This product uses the TMDB API but is not endorsed or certified by TMDB.

*Không commit API key/token lên Git (dùng `.env` theo `.env.example`) và không cache dữ liệu TMDB quá 6 tháng.*
