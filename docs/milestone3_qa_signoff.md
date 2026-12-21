# Biên bản Tổng duyệt Kỹ thuật Mốc 3 & Kiểm thử QA — MovieSeg

- **Đề tài:** Gợi ý phim theo cụm người xem trên MovieLens (*Cluster-Aware Movie Recommendation*)
- **Phạm vi:** Rà soát mã nguồn, thực nghiệm, 6 notebook, FastAPI backend, Next.js frontend, phân tích độ nhạy và kiểm thử server local.
- **Kết quả:** **ĐẠT** — Đồng bộ số liệu giữa Notebook – Backend – Frontend – Tài liệu, sẵn sàng demo offline.

## 1. Kiểm thử tự động & Kiểm tra tĩnh

| Hạng mục | Lệnh / Công cụ | Kết quả | Trạng thái |
|---|---|---|---|
| Kiểm thử Python (`tests/`) | `python -m pytest -q` | **201 passed**, 0 failed (15.09s) | **ĐẠT** |
| Ánh xạ thể loại TMDB → MovieLens | `python -m src.check_genre_mapping` | **1,894** phim (515 VN, 26 đang chiếu, 6 sắp chiếu), **0 lỗi** | **ĐẠT** |
| Lint Frontend (Next.js) | `cd ui; npm.cmd run lint` | `No ESLint warnings or errors` | **ĐẠT** |
| Production Build Frontend | `cd ui; npm.cmd run build` | Build sạch, `147 kB` route chính, 0 lỗi TS | **ĐẠT** |
| Thực thi 6 Notebook | `notebooks/01`–`06` | **6/6** chạy sạch toàn bộ cell, **0 lỗi** | **ĐẠT** |
| Bảo toàn artifacts đóng băng | `git diff --stat models/ results/` | **0 thay đổi** trên `models/artifacts/*` và `data/processed/*` | **ĐẠT** |

## 2. Kiểm thử trực tiếp trên Server (`:8000` & `:3000`)

### 2.1. Chức năng & Trường hợp biên
- **Bộ hồi quy ([tests/test_semantic_api.py](../tests/test_semantic_api.py)):** Tìm kiếm không dấu/alias, Kids Guard, phân trang `k = 10 → 50` dưới MMR, loại `train + val`, đa nhánh gu (`Your Name + Get Out + Mai + Mad Max`, `Toy Story + Matrix`), hạ hạng phim 0/ít vote, khử trùng lặp 2 chiều `ML ↔ TMDB` (giữ riêng remake *Beauty and the Beast 1991/2017*), validation `422/404`.
- **Kiểm chứng API `:8000`:**
  - `user_id = 42` (`cluster_popularity`): loại `185` phim `train + val` (`0` rò rỉ), `6/10` trúng tập `test`.
  - Đa gu 4 nhánh (`k = 10, λ = 0.75`): top-4 giữ trọn 4 nhánh, ổn định tiền tố tới `k = 50`.
  - `Toy Story + Matrix` (`k = 10, λ = 0.75`): `6` Animation + `4` Action/Sci-Fi người đóng.
  - `Mai + Mắt Biếc` (`k = 10, λ = 0.75`): `#1` *Mùi Đu Đủ Xanh (1993)*, loại *Kiều (2021)* (`4.5/10, 2 vote`).
  - `Toy Story + Mai` (Cold-Start): phạt mềm hoạt hình người lớn, không lọt *South Park*.

### 2.2. Độ trễ phục vụ (`p50 / p95`)

| Endpoint / Kịch bản | Lượt đo | `p50` | `p95 / max` | Ghi chú |
|---|---:|---:|---:|---|
| `GET /movies?q=Mai` | 10 | **3.85 ms** | 21.42 ms | Song ngữ & không dấu |
| `POST /recommend/cold-start (cluster)` | 10 | **39.50 ms** | 62.13 ms | MMR + cụm + luật |
| `GET /recommend/new-releases` (đa gu) | 10 | **38.21 ms** | 50.21 ms | E5 embedding + MMR |
| `GET /users/1/recommendations (cluster_popularity)` | 10 | **5.36 ms** | 29.06 ms | Loại `train + val` |
| `GET /users/1/recommendations (cluster)` | 10 | **7.21 ms** | 17.89 ms | Loại `train + val` |
| `GET /users/1/recommendations (ncf)` | 10 | **8.11 ms** | 32.27 ms | Loại `train + val` |
| `GET /users/1/recommendations (itemcf)` | 10 | **6.57 ms** | 31.21 ms | Loại `train + val` |
| `GET /recommend/new-releases?user_id=4277` (`1,014` phim thích) | 5 | **35.1 ms** | 42.7 ms | Tối ưu từ `~49.68 s` nhờ chỉ mục `O(1)` |

## 3. Thực nghiệm học thuật bổ sung

1. **Độ nhạy số cụm & `n_init = 50` ([src/cluster_sensitivity.py](../src/cluster_sensitivity.py) → [results/cluster_sensitivity.csv](../results/cluster_sensitivity.csv), NB05 Mục 6):**
   - `n_init = 50`: **3/3 seed** tại `k = 5` hội tụ ổn định (`silhouette = 0.1906 ± 0.0001`, cụm Kinh dị `104 ± 0` user).
   - Tại `k = 3` (`silhouette = 0.2153`): thứ tự `H1–H3` giữ nguyên (`Cluster-Aware MF` thua `Global MF` `-0.0131`, `ClusterBias MF` `-0.0008`, `ClusterPopularity` vượt `MostPop` `+0.0346`).
2. **Thước đo khoảng cách (NB02 Mục 4.3):** `Cosine` và `Euclid L1` tương quan cặp rất cao (`Spearman ρ = 0.9429`), trong khi `Pearson` (`0.8554`) và `Jaccard` (`0.5506`) suy giảm trọng số tần suất.
3. **Apriori vs FP-Growth (`3,482` phim, `min_support = 0.05`) & Lọc nhiễu (NB03 Mục 3.1 & 4.1):**
   - Apriori nhanh hơn ở `max_len=2` (`4.61 s` vs `22.07 s`) nhưng tốn **`1,244.57 MB` RAM** (~**13.3×** mức **`93.56 MB`** của FP-Growth).
   - Ngưỡng tuyệt đối `≥ 20` người lọc Cụm 1 (`104` user) từ `830` xuống `6` luật; chỉ `12` luật các cụm có `ΔLift ≥ 0.30` so với toàn cục.

## 4. Các khắc phục kỹ thuật chính

1. **P0 — Đồng bộ kịch bản & tài liệu với NB02/NB05:** Chuẩn hóa nhận định cụm yếu (`0.750` vs `0.688`), H5 bị bác bỏ offline, H4 (`personal > cluster > random > global`), độ thưa toàn tập (`95.74%`) vs train (`97.02%`).
2. **P1 — Đồng bộ served evaluation & tối ưu tốc độ:** Loại `train + val` ở `/users/{id}/recommendations` và tối ưu dedup `O(1)` (`user_id=4277`: `35.1 ms`).
3. **P1 — Đa gu, chất lượng & Kids Guard:** Chia slot theo `seed_groups`, hạ hạng phim `< 10` vote hoặc `< 5.0` điểm, Kids Guard đa tầng + phạt mềm hoạt hình người lớn.
4. **P1/P2 — Race condition UI & `run_all.ps1`:** Chặn race MMR khi đang tải, tự đóng dropdown, hủy request khi đổi chế độ, giữ danh sách khi *Xem thêm* lỗi, ưu tiên `npm run start`.

## 5. Tài liệu trình bày

- Báo cáo LaTeX và Slide 15 phút (dùng số liệu từ `models/artifacts/`, `results/*.csv`, 6 notebook và [demo_script_3min.md](demo_script_3min.md)).
