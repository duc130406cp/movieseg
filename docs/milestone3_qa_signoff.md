# Biên bản Tổng duyệt Kỹ thuật Mốc 3 & Kiểm thử QA — MovieSeg

- **Đề tài:** Gợi ý phim theo cụm người xem trên MovieLens (*Cluster-Aware Movie Recommendation on MovieLens*)
- **Phạm vi:** Rà soát toàn diện mã nguồn, dữ liệu thực nghiệm, 6 notebook, backend FastAPI, frontend Next.js và kiểm thử tự động + thực nghiệm trên server trực tiếp.
- **Kết quả tổng thể:** **ĐẠT** — Sẵn sàng cho demo offline và đóng băng mã nguồn.

---

## 1. Bảng kết quả kiểm thử tự động & kiểm tra tĩnh

| Hạng mục kiểm tra | Lệnh / Công cụ | Kết quả thực đo | Trạng thái |
|---|---|---|---|
| Bộ kiểm thử Python (`tests/`) | `python -m pytest -q` | **194 passed**, 0 failed (15.57s) | **ĐẠT** |
| Kiểm định ánh xạ thể loại TMDB → MovieLens | `python -m src.check_genre_mapping` | **1,873** phim (505 phim Việt, 27 đang chiếu, 6 sắp chiếu), **0 lỗi** | **ĐẠT** |
| Kiểm tra tĩnh & lint Frontend (Next.js) | `cd ui; npm.cmd run lint` | `No ESLint warnings or errors` | **ĐẠT** |
| Biên dịch Production Build Frontend | `cd ui; npm.cmd run build` | Build sạch, 0 lỗi TypeScript/Next.js | **ĐẠT** |
| Khả năng chạy lại toàn bộ 6 Notebook | Kiểm tra cell & output `notebooks/01`–`06` | **6/6 notebook** đã chạy toàn bộ code cell, **0 cell lỗi** | **ĐẠT** |
| Bảo toàn số liệu thực nghiệm đóng băng | `git status -s` | 0 thay đổi trên `models/artifacts/metrics.json`, `results/*.csv`, `data/processed/*.parquet` | **ĐẠT** |

---

## 2. Kiểm thử trực tiếp trên Server (`http://127.0.0.1:8000`)

### 2.1. Tổng hợp bộ ca kiểm thử chức năng & biên
- **Bộ QA RecSys 93 ca** ([run_recsys_qa_suite.py](file:///C:/Users/Admin/.gemini/antigravity/brain/dc9f5fa5-3002-45e3-b007-07910157017a/scratch/run_recsys_qa_suite.py)): **93 / 93 PASS** (tìm kiếm tiếng Việt có/không dấu & alias, Cold-Start đa mô hình, TMDB cá nhân hóa & browse 5 cụm, lọc 4 danh mục `all/now_showing/coming_soon/vn`, validation `422/404`, người dùng `#1–#6040`).
- **Bộ 14 ca rà soát sâu với Codex CLI** ([codex_extra_results.md](file:///C:/Users/Admin/.gemini/antigravity/brain/dc9f5fa5-3002-45e3-b007-07910157017a/scratch/codex_extra_results.md)): **14 / 14 PASS**.
- **Bộ ca kiểm thử UI & E2E trên Chrome**: Loại bỏ hoàn toàn mục `"Chọn nhanh"` và trạng thái chọn sẵn ban đầu, kiểm tra tìm kiếm *Mai* / *Chiikawa*, 0 lỗi console, 0 lỗi HTTP `>= 400`.

### 2.2. Đo độ trễ phục vụ thực tế (`p50 / p95` và benchmark `user_id`)

Đo tuần tự trên backend FastAPI `:8000` sau khi tối ưu chỉ mục khử trùng lặp `O(1)`:

| Endpoint / Kịch bản | Số lượt đo | Độ trễ trung vị (`p50` / `median`) | `p95` / `max` | Ghi chú |
|---|---:|---:|---:|---|
| `GET /movies?q=Mai` | 10 | **3.37 ms** | 18.99 ms | Tìm kiếm song ngữ & không dấu |
| `POST /recommend/cold-start (cluster)` | 10 | **37.31 ms** | 61.75 ms | Bao gồm MMR + gán cụm + giải thích luật |
| `GET /recommend/new-releases` (mixed semantic + MMR) | 10 | **43.93 ms** | 71.92 ms | Trộn nhiều gu + E5 embedding + MMR |
| `GET /users/1/recommendations (cluster_popularity)` | 10 | **6.05 ms** | 7.19 ms | — |
| `GET /users/1/recommendations (cluster)` | 10 | **7.38 ms** | 24.84 ms | — |
| `GET /users/1/recommendations (ncf)` | 10 | **10.17 ms** | 10.72 ms | — |
| `GET /users/1/recommendations (itemcf)` | 10 | **9.00 ms** | 33.37 ms | — |
| `GET /recommend/new-releases?user_id=1` (`31` phim thích) | 5 | **34.0 ms** | 36.6 ms | Tối ưu từ `~1.65 s` xuống `< 40 ms` |
| `GET /recommend/new-releases?user_id=42` (`102` phim thích) | 5 | **28.6 ms** | 38.4 ms | Tối ưu từ `~4.99 s` xuống `< 40 ms` |
| `GET /recommend/new-releases?user_id=4277` (`1,014` phim thích) | 5 | **37.7 ms** | 49.7 ms | Tối ưu từ `~49.68 s` xuống `< 50 ms` |

---

## 3. Nhật ký các vấn đề kỹ thuật đã phát hiện và khắc phục triệt để

1. **Sửa triệt để nút thắt hiệu năng `user_id` mode trên `/recommend/new-releases` (P1):** Chuyển khử trùng lặp `ML ↔ TMDB` từ quét lặp chuỗi `N_catalog × N_liked` sang tra cứu chỉ mục chuẩn hóa `O(1)` (`_get_ml_work_index`, `work_norm_to_rows`), giảm độ trễ của người dùng lịch sử dài (`user_id=4277`) từ **49.68 giây** xuống **37.7 ms**.
2. **Thống nhất & siết chặt Strict Kids Guard (P1):** Dùng chung bộ phân loại Kids cho cả seed lẫn ứng viên; loại phim người lớn thuần `Comedy/Drama/Romance` (*American Beauty*, *Shakespeare in Love*, *Thưa mẹ con đi*) khỏi hồ sơ Kids ngay cả trên các phân khúc nhỏ như `coming_soon` (`total_candidates = 2`), đồng thời giữ đúng các phim hoạt hình/gia đình thật (*Kẻ Trộm Mặt Trăng*, *Người Đẹp và Quái Vật 2017*).
3. **Ổn định phân trang `k = 10 → 50` dưới MMR (P2):** Cố định pool tối thiểu `API_MMR_MIN_POOL = 150` trong API mà không sửa `src/rerank.py`; kết quả kiểm chứng giữ nguyên 100% vị trí top-10..50 khi bấm **"Xem thêm 10 phim"**.
4. **Khử trùng lặp hai chiều & tách bạch phim remake/tái chiếu (P2):** Phân biệt phim remake lệch `> 2` năm (*Beauty and the Beast* 1991 vs 2017) trong khi vẫn khử trùng lặp hai chiều cho bản chiếu lại kinh điển (*Star Wars IV*, *Rosetta*, *Jaws*).
5. **Chống ghép nhầm series theo phụ đề chung & bảo toàn đa sở thích `ML + TMDB` (P2):** Bỏ trích xuất phụ đề sau dấu `:` tránh gộp nhầm `: The Movie` / `: The Beginning`, giữ đúng franchise ngắn (*Dune*); bổ sung seed đại diện ngữ nghĩa cho phim MovieLens khi trộn với phim TMDB (*Toy Story + Mai* giữ được đồng thời cả `Animation` lẫn `Phim Việt`).
6. **Làm gọn UX Tab 4 & đồng bộ `README.md` (P2):** Gỡ bỏ khối `"Chọn nhanh"` và trạng thái chọn sẵn ban đầu trong [ui/src/app/page.tsx](file:///f:/movieseg/ui/src/app/page.tsx), cập nhật mô tả chính xác kiến trúc từng endpoint và độ đo thực nghiệm trong [README.md](file:///f:/movieseg/README.md).

---

## 4. Hạng mục phi-code còn lại do nhóm tự hoàn thiện

- **Báo cáo LaTeX hoàn chỉnh** (đọc số liệu từ `models/artifacts/metrics.json`, `results/*.csv` và 6 notebook).
- **Slide thuyết trình 15 phút** và ít nhất **1 buổi tổng duyệt (rehearsal)** cả nhóm theo [demo_script_3min.md](file:///f:/movieseg/docs/demo_script_3min.md).
