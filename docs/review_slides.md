# Nhận xét & Đề xuất cải thiện Slide thuyết trình — MovieSeg

- **Tài liệu rà soát:** `docs/slides/main.tex` (519 dòng), `docs/slides/main.pdf` (16 trang, tỷ lệ 16:9), cùng các hình trong `docs/slides/figures/`.
- **Phiên bản đối chiếu:** Commit `4cee43e` trên nhánh `main` (đối chiếu với `docs/report/report.tex`, `docs/demo_script_3min.md`, `docs/milestone3_qa_signoff.md`, `models/artifacts/` và `results/`).

---

## 1. Đánh giá tổng quan

### Điểm mạnh nổi bật
- **Thiết kế gọn, hiện đại, đúng chuẩn học thuật:** Bảng màu Navy – Red – Blue thống nhất với biểu đồ từ `make_figures.py`, lề thoáng, không nhồi nhét đoạn văn dài.
- **Nhịp trình bày hợp lý cho khung 15 phút:** 16 trang (14 trang nội dung + bìa + cảm ơn), trung bình ~50 giây/slide + 3 phút demo trực tiếp.
- **Kể chuyện tốt theo dữ liệu:** Mỗi slide kết quả đều có khung kết luận (takeaway box) màu xanh nhạt giúp người nghe nắm ngay thông điệp chính.

### Các vấn đề chính cần sửa
Soi trực tiếp từng trang `main.pdf` và đối chiếu với mã nguồn cho thấy có **5 lỗi P0 cần sửa ngay** (sai số lượng test, lỗi giãn dòng xấu ở Slide 9, ảnh chụp quá nhỏ không đọc được ở Slide 14, chữ/legend chồng chéo trên 3 biểu đồ, và mâu thuẫn nội dung với kịch bản demo), cùng nhiều điểm **P1/P2** giúp bài thuyết trình sắc nét và chắc chắn hơn khi trả lời phản biện.

---

## 2. P0 — Lỗi sai số liệu, lỗi hiển thị & mâu thuẫn cần sửa ngay

### P0.1. Sai số lượng ca kiểm thử ở Slide 13
- **Vị trí:** Slide 13 (`docs/slides/main.tex`, dòng 456).
- **Hiện tại:** `177 ca kiểm thử pytest; 6 notebook chạy sạch.`
- **Thực tế:** Repo hiện có **201 ca kiểm thử** trong 20 tệp (`198 passed, 3 skipped` khi không có `numba`; biên bản QA `docs/milestone3_qa_signoff.md` ghi `198 passed`).
- **Cách sửa:** Đổi thành `201 ca kiểm thử pytest (198 đạt, 3 skip numba); 6 notebook chạy sạch.` hoặc `198+ ca kiểm thử pytest; 6 notebook chạy sạch.` — đồng bộ với báo cáo.

### P0.2. Lỗi giãn dòng bất thường ở chú thích Slide 9
- **Vị trí:** Slide 9 (`docs/slides/main.tex`, dòng 379; nhìn thấy rõ trên `main.pdf` trang 9).
- **Hiện tại:** Đoạn `{\footnotesize\color{Muted} Mọi hiệu trừ H2 ...}` thiếu lệnh `\par` trước dấu đóng `}` nên LaTeX áp khoảng cách dòng của cỡ chữ thường (`14pt`) lên chữ `\footnotesize`, làm 3 dòng chú thích bị giãn thưa bất thường và dính sát đường `\bottomrule` của bảng.
- **Cách sửa:** Tăng khoảng cách trên và thêm `\par` bên trong nhóm:
  ```latex
  \vspace{2.5mm}
  {\footnotesize\color{Muted} Mọi hiệu trừ H2 có ý nghĩa sau hiệu chỉnh Holm. H5 ở $n = 5$ (tương tự ở $n = 3, 10$). Kết luận H1--H3 giữ nguyên khi $k = 3$.\par}
  ```

### P0.3. Ảnh giao diện ở Slide 14 quá nhỏ, không đọc được khi chiếu
- **Vị trí:** Slide 14 (`docs/slides/main.tex`, dòng 477–486; `main.pdf` trang 14).
- **Vấn đề:**
  1. Hai ảnh chụp toàn màn hình (`demo_recommend.png` và `demo_models.png`) bị thu nhỏ còn 49% chiều rộng slide (~7 cm mỗi ảnh) — toàn bộ chữ trong bảng 8 mô hình ở ảnh phải và nhãn luật `Lift 1.92×` ở ảnh trái **quá nhỏ để đọc trên máy chiếu**.
  2. Tab 5 (*So sánh mô hình*) vốn đã được trình bày bằng biểu đồ rất rõ ở Slide 8, nên chụp lại nguyên trang Tab 5 bị lặp thông tin.
  3. Ảnh `demo_recommend.png` chỉ chụp khối MovieLens, **không thể hiện khối TMDB (Phim Việt / chiếu rạp)** dù đây là điểm nhấn lớn của ứng dụng.
- **Cách sửa đề xuất:**
  - **Phương án 1 (khuyến nghị khi có demo trực tiếp):** Biến Slide 14 thành slide **Chuyển tiếp Demo trực tiếp (3 phút)** gồm 1 ảnh phóng to (crop sát) phần gợi ý **MovieLens + TMDB** (có khoanh đỏ 2 vùng: luật kết hợp & phim TMDB) ở bên trái, và 3 bước kịch bản demo nhanh (`TC1 Matrix`, `TC2 Kids Guard & Đa gu`, `TC3 User #42 + MMR`) ở bên phải.
  - **Phương án 2 (nếu chỉ chiếu ảnh tĩnh):** Tách thành 2 ảnh lớn theo chiều ngang hoặc crop cận cảnh từng vùng quan trọng để cỡ chữ đọc được từ cuối phòng.

### P0.4. Chồng chéo chữ và hộp chú thích trên 3 biểu đồ PNG
Các biểu đồ trong `docs/slides/figures/` được sinh từ `docs/report/make_figures.py` nên kế thừa 3 lỗi nhìn thấy rất rõ trên slide:
1. **Slide 11 (`cold_start.png`):** Hộp legend đè trực tiếp lên 2 đường `Hồ sơ cụm` và `Phổ biến trong cụm`.
2. **Slide 12 (`mmr_tradeoff.png`):** Nhãn `λ=1.00` bên biểu đồ trái (`ClusterPop`) đè lên đường cong màu đỏ; nhãn `λ=0.50` bên phải sát mép khung.
3. **Slide 4 (`k_selection.png`):** Nhãn trục `Davies-Bouldin (thấp hơn tốt hơn)` và `Cụm nhỏ nhất (% user)` ở chính giữa hai biểu đồ sát nhau.
- **Cách sửa:** Sửa trực tiếp trong `docs/report/make_figures.py` rồi chạy lại để cập nhật đồng bộ cả báo cáo và slide.

### P0.5. Mâu thuẫn giữa Slide và Kịch bản Demo 3 phút (`docs/demo_script_3min.md`)
- **H1:** Slide 9 ghi **`H1: ủng hộ (kém hơn)`**, trong khi `docs/demo_script_3min.md` (dòng 45) lại ghi **`H1 bác bỏ`**. Nếu người thuyết trình slide và người chạy demo nói khác nhau trước giảng viên sẽ mất điểm rất đáng tiếc.
- **RAM FP-Growth:** Slide 6 ghi **`93,6 MB`**, còn `docs/demo_script_3min.md` (dòng 23) ghi **`~88,5 MB`**.
- **Cách sửa:** Đồng bộ `docs/demo_script_3min.md` theo đúng số liệu của báo cáo và slide (`H1 ủng hộ`, `93,6 MB`).

---

## 3. P1 — Góp ý chi tiết từng slide (Nội dung & độ chính xác)

| Slide | Tiêu đề hiện tại | Nhận xét cụ thể & Đề xuất cải thiện |
|---|---|---|
| **1** | Trang bìa | - Thiếu tên dự án **`MovieSeg`** trong tiêu đề chính (dù có định nghĩa `\InstituteName` ở dòng 20 nhưng **chưa hề sử dụng** ở đâu trong toàn file!).<br>- Thiếu dòng tên trường (`Trường ĐH Công nghệ – ĐHQGHN`) và thời gian (`Hà Nội, 2026`).<br>- **Đề xuất:** Thêm `MovieSeg:` ở đầu tiêu đề chính, thêm `Hà Nội, 2026`, và đặt `\InstituteName` vào góc trái thanh `footline` ở các slide nội dung. |
| **2** | `01` Đặt vấn đề & câu hỏi nghiên cứu | - Khung xanh cuối trang nhắc `H1--H5` nhưng chưa giải thích H1–H5 là gì (khán giả phải đợi tận 7 slide mới thấy ở Slide 9).<br>- Thiếu một sơ đồ lộ trình ngắn (Agenda / Pipeline 4 bước) cho toàn bài thuyết trình.<br>- **Đề xuất:** Tóm tắt 1 dòng trong khung xanh về 3 hướng kiểm định của H1–H5 (*tách mô hình MF · tín hiệu phổ biến/phim mới · cold-start*), hoặc thêm 1 slide nhỏ tổng quan pipeline trước Slide 3. |
| **3** | `02` Dữ liệu MovieLens 1M & cách chia tập | - Chú thích dưới hình ghi **`57%`** trong khi 2 cột ngay phía trên ghi `34,9% + 22,6% = 57,5%` → nên sửa thành **`57,5%`**.<br>- Bảng bên trái dùng `\resizebox{0.9\linewidth}{!}` khiến chữ trong bảng to hơn hẳn bullet bên dưới → cố định cỡ `\small` cho cân đối.<br>- Nên bổ sung 1 ý ngắn về **phân bố đuôi dài** (*Comedy/Drama ~250k lượt, top phim >2.000 lượt*) để dẫn mạch tự nhiên sang Slide 8, và ghi rõ hồ sơ L1 đếm phim **`≥ 3` sao trên train**. |
| **4** | `03` Phân cụm: chọn k | - Sửa khoảng cách nhãn trục giữa ở `k_selection.png`.<br>- Nên ghi rõ **`Silhouette = 0,191`** tại `k = 5` trong khung trái.<br>- Khung phải dễ làm người nghe hiểu nhầm pipeline chính chạy `n_init = 50`; nên ghi rõ *"tăng lên `n_init = 50` trong kiểm tra ổn định đạt ARI 0,998 (10/10 seed giữ cụm Horror)"*. |
| **5** | `03` Năm nhóm khán giả (RQ1) | - **Lỗi làm tròn bất đẳng thức:** Bullet ghi `Cramér's V ≤ 0,25` (thực tế Giới tính là `0,251 > 0,25`) và `ARI ≤ 0,26` (thực tế K-Means–Agglomerative là `0,262 > 0,26`) → sửa thành `Cramér's V: 0,09–0,25` (hoặc `≤ 0,251`) và `ARI ≈ 0,16–0,26`.<br>- Thêm cột **`Tỷ lệ (%)`** trong bảng để nổi bật sự chênh lệch kích thước cụm (`1,7%` vs `41,2%`). |
| **6** | `04` Luật kết hợp (RQ2) | - Bullet ghi `Theo cụm: 3.709 luật` rồi xuống dòng `88,6%` mà không ghi **`3.379 luật duy nhất`** (`2.993 / 3.379 = 88,58%`) → bổ sung `(3.379 luật duy nhất)` để phép tính khớp hoàn toàn.<br>- Thêm chú thích nhỏ `(6 user)` cạnh dòng `Contact ⇒ The Matrix` trong bảng để nối trực tiếp với hộp cảnh báo Cụm Horror bên dưới. |
| **7** | `05` Tám mô hình & quy trình đánh giá | - Đồng bộ với commit `4cee43e` của báo cáo: ghi chú ngắn cạnh NCF là **`(MLP, học MSE)`** để tránh giảng viên hiểu nhầm là NeuMF đầy đủ.<br>- Ghi rõ `ClusterPop (w = 1,0)` và dừng sớm MF theo `val_RMSE`. |
| **8** | `06` Kết quả: ClusterPop xếp hạng tốt nhất | - Sắp xếp lại thứ tự `model_comparison.png` tăng dần theo `NDCG@10` để thanh `Baseline (0.0727)` không nằm dưới `Item-CF (0.0342)` và `NCF (0.0499)`.<br>- Thêm 1 cụm ngắn giải thích **nguyên nhân** Global MF tốt về RMSE nhưng thấp về NDCG@10 (*học MSE trên điểm tường minh thay vì hàm mất mát xếp hạng + thiên lệch độ phổ biến*). |
| **9** | `06` Kiểm định H1–H5 trên NDCG@10 | - Sửa lỗi `\par` ở chú thích chân bảng (P0.2).<br>- Thêm cột **`p_Holm`** vào bảng để chứng minh độ tin cậy thống kê.<br>- Ghi rõ hướng của H1 (*"H1 dự đoán tách cụm kém hơn"*) ngay trong bảng hoặc câu dẫn để người nghe hiểu ngay tại sao `-0,0086` là *ủng hộ* còn `-0,0186` là *bác bỏ*. |
| **10** | `07` Ai được lợi từ phân cụm? | - Hiện slide chỉ nói kết quả theo cụm, **bỏ qua kết quả theo mức độ hoạt động** (`by_activity_ndcg.png` đã được xuất trong `docs/slides/figures/` nhưng không dùng!) và **cụm trong không gian ẩn**.<br>- Đề xuất: Thêm 1 dòng ghi chú ngắn (*"Lợi ích ClusterPop giữ vững ở cả 3 mức hoạt động; cụm thể loại tốt hơn cụm ẩn `p_u`"*) và đưa biểu đồ `by_activity_ndcg.png` vào Backup Slide. |
| **11** | `08` Người dùng mới (H5) và phim mới (H4) | - Sửa chồng hộp legend trong `cold_start.png` (P0.4).<br>- Thu nhỏ 2 dòng chú thích dưới hình từ `\small` xuống `\footnotesize` để phân cấp thị giác rõ hơn so với khung takeaway dưới cùng.<br>- Làm sắc khung kết luận cuối: nêu rõ hồ sơ cụm hữu ích nhất **khi chưa có đủ lịch sử cá nhân / chế độ duyệt cụm**, còn khi có phim mồi thì kết hợp thêm hồ sơ cá nhân + embedding TMDB. |
| **12** | `09` Đa dạng hóa danh sách bằng MMR | - Sửa chồng nhãn `λ=1.00` trên `mmr_tradeoff.png` (P0.4).<br>- Cân bằng chiều cao 2 hộp xanh dưới cùng (hiện trái 3 dòng, phải 4 dòng — rút gọn 2–3 từ ở hộp phải sẽ cân đối đẹp mắt).<br>- Bổ sung `embedding E5` bên cạnh `thể loại, nhân tố ẩn, khóa series`. |
| **13** | `10` Ứng dụng web | - Sửa `177` → `201 ca kiểm thử` (P0.1).<br>- Bổ sung thông tin `p_95 < 65 ms` (mọi kịch bản) và chú thích dòng cuối đo 5 lượt.<br>- Có thể thêm sơ đồ 1 dòng mảnh (`MovieLens + TMDB → artifacts → FastAPI → Next.js`) ở dưới bảng hoặc trên đầu slide để thay cho cảm giác nhiều chữ. |
| **14** | `11` Giao diện | - Khắc phục ảnh quá nhỏ và thiếu khối TMDB (xem chi tiết ở **P0.3**). |
| **15** | `12` Kết luận, hạn chế & hướng phát triển | - Bổ sung vào mục *Hạn chế* 2 ý quan trọng từ báo cáo: **(1) NCF chỉ dùng nhánh MLP học MSE** và **(2) khối TMDB chưa có đánh giá định lượng trên người dùng thật**. |
| **16** | Cảm ơn | - Thêm dòng phụ **Hỏi đáp (Q&A)** và đường dẫn GitHub repo (hoặc QR code) của dự án để tăng tính chuyên nghiệp. |

---

## 4. P2 — Cấu trúc phần, vệ sinh file & chuẩn bị Q&A (15 phút)

### 4.1. Gộp lại hệ thống đánh số phần (`\sectionindex`)
Hiện bộ slide có 14 slide nội dung nhưng dùng tới **12 mã phần (`01` đến `12`)** — gần như mỗi slide 1 mã phần riêng, làm mất tác dụng định hướng cấu trúc. Đề xuất gom gọn về **6 phần lớn**:

| Mã | Tên phần | Các slide |
|---|---|---|
| `01` | Đặt vấn đề & Dữ liệu | Slide 2–3 |
| `02` | Phân khúc khán giả (RQ1) | Slide 4–5 |
| `03` | Luật kết hợp (RQ2) | Slide 6 |
| `04` | Mô hình & Đánh giá (RQ3) | Slide 7–12 |
| `05` | Ứng dụng web & Demo | Slide 13–14 |
| `06` | Kết luận & Hướng phát triển | Slide 15 |

### 4.2. Tận dụng thanh chân trang (`footline`) và dọn file thừa
- Hiện `\InstituteName` đã khai báo ở dòng 20 `main.tex` nhưng không in ra đâu; đưa vào góc trái `footline` (cùng số trang ở góc phải) sẽ giúp bố cục slide cân bằng hơn hẳn.
- Dọn hoặc tận dụng 3 file ảnh hiện chưa được gọi trong `main.tex`:
  - `docs/slides/figures/by_activity_ndcg.png` → nên đưa vào **Backup Slide**.
  - `docs/slides/figures/top_genres.png` và `docs/slides/figures/cluster_sizes.png` → xóa nếu không dùng (hoặc tách nhánh xuất trong `make_figures.py`) để thư mục slide gọn sạch.

### 4.3. Gợi ý phân bổ thời lượng 15 phút & bộ Backup Slides cho Q&A
- **Phân bổ thời gian đề xuất (tổng ~14,5 phút):**
  - Slide 1–3 (Mở đầu & Dữ liệu): ~2,0 phút.
  - Slide 4–6 (RQ1 Phân cụm & RQ2 Luật kết hợp): ~2,5 phút.
  - Slide 7–12 (RQ3 Mô hình, H1–H5, Ai được lợi, Cold-start/Phim mới, MMR): ~5,5 phút *(trọng tâm ăn điểm)*.
  - Slide 13–14 + **Demo trực tiếp** (theo `docs/demo_script_3min.md`): ~3,5 phút.
  - Slide 15–16 (Kết luận & Hạn chế): ~1,0 phút.
- **Nên thêm 3–4 Backup Slides** sau Slide 16 (dùng `\appendix` để không làm tăng `\inserttotalframenumber` phần chính) nhằm đón đầu câu hỏi phản biện:
  1. **Backup A — Bảng đầy đủ 8 mô hình (`mean ± std`):** gồm RMSE, MAE, P@10, R@10, NDCG@10, Coverage, Diversity, Novelty (trả lời câu hỏi *"RMSE của từng mô hình thế nào?"*).
  2. **Backup B — Theo mức độ hoạt động (`by_activity_ndcg.png`) & Cụm không gian ẩn ($p_u$) + Độ nhạy $k = 3$:** chứng minh kết luận H1–H3 bền vững.
  3. **Backup C — Tại sao MF/NCF/Item-CF có NDCG@10 thấp hơn MostPop:** tóm tắt 3 ý (*MSE pointwise vs ranking loss*, *popularity bias trên MovieLens 1M*, *Item-CF `min_common_users=2` không shrinkage*).
  4. **Backup D — Công thức chấm điểm thực tế của API (Cold-Start & TMDB):** cho thấy độ sâu kỹ thuật của hệ thống khi giảng viên hỏi *"Gợi ý phim trên web thực sự tính điểm kiểu gì?"*.

---

## 5. Checklist sửa nhanh trước buổi thuyết trình

- [ ] Sửa **P0**: `177` → `201` test (Slide 13), thêm `\par` ở chú thích Slide 9, làm lại Slide 14 (phóng to + có khối TMDB / cầu nối demo), sửa 3 biểu đồ chồng chữ trong `make_figures.py`, và đồng bộ `H1` + `93,6 MB` trong `docs/demo_script_3min.md`.
- [ ] Sửa độ chính xác số nhỏ ở Slide 3 (`57,5%`), Slide 5 (`Cramér's V` & `ARI`), Slide 6 (`3.379 luật duy nhất`), Slide 7 (`NCF: MLP + MSE`), Slide 15 (hạn chế NCF & TMDB).
- [ ] Gộp 12 mã section xuống 6 phần, hiển thị `\InstituteName` ở `footline`, thêm `MovieSeg` vào Slide 1.
- [ ] Thêm 3–4 Backup Slides sau Slide 16 cho phần Q&A.
- [ ] Biên dịch lại bằng `xelatex main.tex` (2 lần) và xem thử ở chế độ toàn màn hình trước khi thuyết trình.
