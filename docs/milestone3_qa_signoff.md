# Biên bản Tổng duyệt Kỹ thuật Mốc 3 & Kiểm thử QA — MovieSeg

- **Đề tài:** Gợi ý phim theo cụm người xem trên MovieLens (*Cluster-Aware Movie Recommendation on MovieLens*)
- **Phạm vi:** Tổng duyệt toàn diện mã nguồn, dữ liệu thực nghiệm, 6 notebook, backend FastAPI, frontend Next.js, phân tích độ nhạy và kiểm thử trực tiếp trên server local.
- **Kết quả tổng thể:** **ĐẠT** — Đồng bộ số liệu giữa Notebook – Backend – Frontend – Tài liệu, sẵn sàng cho demo offline.

---

## 1. Bảng kết quả kiểm thử tự động & kiểm tra tĩnh

| Hạng mục kiểm tra | Lệnh / Công cụ | Kết quả thực đo | Trạng thái |
|---|---|---|---|
| Bộ kiểm thử Python (`tests/`) | `python -m pytest -q` | **198 passed**, 0 failed (15.60s) | **ĐẠT** |
| Kiểm định ánh xạ thể loại TMDB → MovieLens | `python -m src.check_genre_mapping` | **1,873** phim (505 phim Việt, 27 đang chiếu, 6 sắp chiếu), **0 lỗi** | **ĐẠT** |
| Kiểm tra tĩnh & lint Frontend (Next.js) | `cd ui; npm.cmd run lint` | `No ESLint warnings or errors` | **ĐẠT** |
| Biên dịch Production Build Frontend | `cd ui; npm.cmd run build` | Build sạch, `147 kB` route chính, 0 lỗi TypeScript | **ĐẠT** |
| Khả năng chạy lại toàn bộ 6 Notebook | Thực thi & kiểm tra `notebooks/01`–`06` | **6/6 notebook** chạy sạch toàn bộ code cell, **0 cell lỗi** | **ĐẠT** |
| Bảo toàn số liệu thực nghiệm đóng băng | `git diff --stat models/ results/` | **0 thay đổi** trên `models/artifacts/*`, `results/*.csv` cũ và `data/processed/*.parquet` | **ĐẠT** |

---

## 2. Kiểm thử trực tiếp trên Server (`http://127.0.0.1:8000` & `http://localhost:3000`)

### 2.1. Tổng hợp các đợt kiểm thử chức năng & biên
- **Bộ kiểm thử hồi quy trong repo ([tests/test_semantic_api.py](file:///f:/movieseg/tests/test_semantic_api.py)):** Bao phủ tìm kiếm tiếng Việt/alias, Kids Guard chặt, ổn định phân trang `k = 10 → 50` dưới MMR, loại `train + val` cho người dùng hiện có, bảo toàn đa nhánh gu (`Your Name + Get Out + Mai + Mad Max` và `Toy Story + Matrix`), chống phim 0/ít vote leo đầu, khử trùng lặp 2 chiều `ML ↔ TMDB` (kể cả tái chiếu *Star Wars IV*, *Rosetta*, *Jaws* nhưng tách riêng remake *Beauty and the Beast 1991/2017*), validation `422/404`.
- **Kiểm chứng trực tiếp bổ sung trên API `:8000`:**
  - **Người dùng hiện có (`user_id = 42`, `cluster_popularity`):** Loại `185` phim trong `train + val` (`0` rò rỉ), đạt `6/10` phim trúng tập `test`.
  - **Đa gu hỗn hợp 4 nhánh (`Your Name + Get Out + Mai + Mad Max`, `k = 10, λ = 0.75`):** Top-4 giữ trọn cả 4 nhánh (*Furiosa*, *Dáng Hình Thanh Âm*, *Tội Đồ*, *Taxi, em tên gì?*), giữ nguyên 100% tiền tố khi mở rộng `k = 50`.
  - **Đa gu MovieLens (`Toy Story + Matrix`, `k = 10, λ = 0.75`):** Trả `6` phim `Animation` + `4` phim hành động/khoa học viễn tưởng người đóng, tiền tố `k = 50` ổn định.
  - **Tâm lý Việt (`Mai + Mắt Biếc`, `k = 10, λ = 0.75`):** `#1` là *Mùi Đu Đủ Xanh (1993)* (`225` vote, `6.97`), loại *Kiều (2021)* (`4.5/10, 2 vote`) khỏi top-10.
  - **Trộn Kids + người lớn (`Toy Story + Mai` Cold-Start):** Phạt mềm hoạt hình người lớn, không lọt *South Park (2700)* vào top-10.

### 2.2. Đo độ trễ phục vụ thực tế (`p50 / p95` và benchmark `user_id`)

| Endpoint / Kịch bản | Số lượt đo | Trung vị (`p50` / `median`) | `p95` / `max` | Ghi chú |
|---|---:|---:|---:|---|
| `GET /movies?q=Mai` | 10 | **3.85 ms** | 21.42 ms | Tìm kiếm song ngữ & không dấu |
| `POST /recommend/cold-start (cluster)` | 10 | **39.50 ms** | 62.13 ms | MMR + gán cụm + giải thích luật |
| `GET /recommend/new-releases` (mixed semantic + MMR) | 10 | **38.21 ms** | 50.21 ms | Đa gu + E5 embedding + MMR |
| `GET /users/1/recommendations (cluster_popularity)` | 10 | **5.36 ms** | 29.06 ms | Loại `train + val` |
| `GET /users/1/recommendations (cluster)` | 10 | **7.21 ms** | 17.89 ms | Loại `train + val` |
| `GET /users/1/recommendations (ncf)` | 10 | **8.11 ms** | 32.27 ms | Loại `train + val` |
| `GET /users/1/recommendations (itemcf)` | 10 | **6.57 ms** | 31.21 ms | Loại `train + val` |
| `GET /recommend/new-releases?user_id=4277` (`1,014` phim thích) | 5 | **35.1 ms** | 42.7 ms | Tối ưu từ `~49.68 s` xuống `< 50 ms` nhờ chỉ mục `O(1)` |

---

## 3. Thực nghiệm học thuật bổ sung (giữ nguyên số liệu đóng băng)

1. **Độ nhạy số cụm & `n_init = 50` ([src/cluster_sensitivity.py](file:///f:/movieseg/src/cluster_sensitivity.py) → [results/cluster_sensitivity.csv](file:///f:/movieseg/results/cluster_sensitivity.csv), tổng hợp tại NB05 Mục 6):**
   - Với `n_init = 50`, cả **3/3 seed** tại `k = 5` đều hội tụ ổn định (`silhouette = 0.1906 ± 0.0001`, giữ cụm ngách Kinh dị `104 ± 0` người).
   - Ở `k = 3` (`silhouette = 0.2153`), toàn bộ kết luận `H1–H3` giữ nguyên thứ tự: `Cluster-Aware MF` thua `Global MF` (`ΔNDCG@10 = -0.0131` ở `k=3` vs `-0.0098` ở `k=5`), `ClusterBias MF` tương đương `Global MF` (`-0.0008`), và `ClusterPopularity` vượt `MostPop` (`+0.0346` ở `k=3` vs `+0.0375` ở `k=5`).
2. **Thước đo khoảng cách & độ tương tự (NB02 Mục 4.3):** Đối chiếu 4 thước đo (`Euclid L1`, `Cosine`, `Pearson`, `Jaccard` nhị phân); `Cosine` và `Euclid L1` có tương quan thứ bậc cặp rất cao (`Spearman ρ = 0.9429`), trong khi `Pearson` (`0.8554`) và `Jaccard` (`0.5506`) làm suy giảm hoặc mất trọng số tần suất.
3. **Apriori vs FP-Growth trên giỏ 3,482 phim & Kiểm soát nhiễu cụm (NB03 Mục 3.1 & 4.1):**
   - Ở `min_support = 0.05` trên giỏ `3,482` phim, Apriori chạy nhanh hơn ở `max_len=2` (`4.61 s` vs `22.07 s`) nhưng chiếm đỉnh **`1,244.57 MB` RAM** (gấp **~13.3 lần** mức **`93.56 MB`** của FP-Growth), minh chứng trực tiếp lý do chọn FP-Growth về tính an toàn bộ nhớ.
   - Siết thêm ngưỡng tuyệt đối `≥ 20` người lọc Cụm 1 (`104` user) từ `830` luật xuống `6` luật; chỉ `12` luật trên các cụm có `ΔLift ≥ 0.30` so với toàn cục, khẳng định phần lớn luật "riêng cụm" là mẫu đồng sở thích tập trung mật độ cục bộ chứ không hoàn toàn độc quyền.

---

## 4. Nhật ký các vấn đề kỹ thuật đã khắc phục

1. **P0 — Đồng bộ kịch bản demo & tài liệu với kết luận trung thực của NB02/NB05:** Chỉnh lại nhận định về cấu trúc cụm (`0.750` vs `0.688` — yếu), kết quả H5 bị bác bỏ trên MovieLens offline, tương quan H4 (`personal > cluster > random > global`), độ thưa toàn tập (`95.74%`) vs train (`97.02%`), và nhãn "top phim đánh giá nhiều nhất".
2. **P1 — Loại `train + val` ở `/users/{id}/recommendations` & tối ưu dedup `O(1)`:** Đồng bộ giao thức phục vụ với `evaluate()` và hạ độ trễ `user_id=4277` xuống `35.1 ms`.
3. **P1 — Bảo toàn đa nhánh gu (`ML + TMDB` và nhiều gu TMDB) + hạ hạng phim ít vote + Kids Guard đa tầng:** Chia slot theo `seed_groups` và bảo vệ thể loại/ngôn ngữ riêng từng seed; siết phạt phim `catalog` dưới 10 vote hoặc điểm `< 5.0`; thống nhất Kids Guard trên cả seed/candidate và thêm phạt mềm hoạt hình người lớn khi trộn Kids + người lớn.
4. **P1/P2 — Sửa race condition & UX trên UI + tối ưu `run_all.ps1`:** Sửa `handleChangeMmrLambda` khi đang tải, tự đóng dropdown sau khi chọn phim, hủy request cũ khi đổi chế độ, giữ nguyên danh sách nếu bấm *Xem thêm* lỗi, thêm fallback ảnh dropdown và ưu tiên `npm run start` khi `.next` đã build sẵn.

---

## 5. Hạng mục phi-code do nhóm tự hoàn thiện

- **Báo cáo LaTeX hoàn chỉnh** và **Slide thuyết trình 15 phút** (đọc trực tiếp từ `models/artifacts/`, `results/*.csv`, 6 notebook và kịch bản [demo_script_3min.md](file:///f:/movieseg/docs/demo_script_3min.md)).
