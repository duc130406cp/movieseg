# Nhận xét & Đề xuất cải thiện Báo cáo — MovieSeg

- **Tài liệu rà soát:** `docs/report/report.tex` (1.137 dòng), `docs/report/report.pdf` (42 trang), `docs/report/make_figures.py`, cùng các ảnh trong `docs/report/figures/`.
- **Phiên bản đối chiếu:** Commit `4cee43e` trên nhánh `main` (so khớp trực tiếp với `src/`, `api/main.py`, `tests/`, `models/artifacts/`, `results/`, `notebooks/` và `docs/milestone3_qa_signoff.md`).

---

## 1. Đánh giá tổng quan

### Điểm mạnh nổi bật
- **Mạch nghiên cứu chặt chẽ và rõ mục tiêu:** Cấu trúc xuyên suốt theo 3 câu hỏi nghiên cứu (RQ1–RQ3) và 5 giả thuyết cố định trước (H1–H5), gắn kết trực tiếp từ phần dữ liệu → phân cụm → luật kết hợp → 8 mô hình → ứng dụng web.
- **Thái độ khoa học trung thực, thuyết phục:** Dám báo cáo kết quả âm (bác bỏ H5, phân cụm tách biệt yếu với `Silhouette = 0,191`, cụm Horror nhỏ dễ sinh luật nhiễu), và ở commit `4cee43e` đã bổ sung rất kịp thời lưu ý rằng biến thể NCF chỉ có nhánh MLP + học MSE.
- **Đánh giá thống kê nghiêm túc:** Lặp 3 seed, dùng Wilcoxon signed-rank ghép cặp theo user, bootstrap KTC 95% (1.000 lần), hiệu chỉnh đa kiểm định Holm ($\alpha = 0{,}05$), kèm các thí nghiệm đối chứng độ nhạy ($k = 3$, cụm không gian ẩn $p_u$, `n_init = 50`).
- **Tính hoàn thiện sản phẩm cao:** Hệ thống web FastAPI + Next.js chạy offline, đồng bộ artifact với notebook và có bảng đo độ trễ phục vụ thực tế (`p50 / p95`).
- **Hình thức tổng thể sạch sẽ:** Bìa chuẩn mẫu Trường ĐH Công nghệ – ĐHQGHN, bảng dùng `booktabs`, hình vẽ dạng vector PDF sắc nét.

### Điểm cốt lõi cần khắc phục trước khi nộp
Dù nội dung cốt lõi tốt, khi đối chiếu chéo từng dòng mã nguồn, artifact và trang PDF đã xuất bản, vẫn còn **6 lỗi mâu thuẫn sự thật/số liệu với mã nguồn (P0)**, **5 nhóm điểm thiếu về học thuật/biểu đồ (P1)** và một số **lỗi dàn trang LaTeX (P2)** (trang cô nhi 4 dòng, ngắt từ lỗi trong `\path`, hình minh họa bị đẩy sau mục kiểm thử).

---

## 2. P0 — Lỗi mâu thuẫn với mã nguồn & dữ liệu (Cần sửa ngay)

### P0.1. Sai tuyên bố "`Pipeline vì vậy dùng n_init = 50`"
- **Vị trí:** `docs/report/report.tex` (Mục IV.2, dòng 583; `report.pdf` trang 14 / PDF trang 22).
- **Nội dung hiện tại:** *"Khi tăng lên `n_init = 50`, ARI trung bình đạt 0,998 và cả 10/10 seed đều tìm thấy cụm Horror. **Pipeline vì vậy dùng `n_init = 50`.**"*
- **Thực tế trong mã nguồn & artifact:**
  - `src/clustering.py` (dòng 218): mặc định `fit_best_clustering(..., n_init: int = 10)`.
  - `src/train.py` (dòng 253): gọi `fit_best_clustering(...)` không truyền `n_init` → dùng `n_init = 10`.
  - `models/artifacts/cluster_model.joblib`: kiểm tra `get_params()` xác nhận `'n_init': 10`.
  - `tests/test_clustering_rq1.py`: có test `test_fit_best_clustering_default_n_init_unchanged` bảo vệ mặc định `10`.
  - Thực tế `n_init = 50` chỉ được chạy trong thí nghiệm kiểm tra ổn định (`notebooks/02_clustering.ipynb`) và kiểm tra độ nhạy (`src/cluster_sensitivity.py`).
- **Cách sửa đề xuất:** Không sửa artifact đã đóng băng; chỉnh câu văn cho trung thực với code:
  > *"Với `n_init = 10`, các seed 0, 1, 2 của pipeline chính đều hội tụ về nghiệm có cụm Horror; thí nghiệm kiểm tra ổn định (`notebooks/02_clustering.ipynb`) và độ nhạy (`src/cluster_sensitivity.py`) xác nhận việc nâng lên `n_init = 50` đưa ARI 10 seed lên 0,998 (10/10 seed tìm thấy cụm Horror) và giữ nguyên kết luận H1–H3."*

### P0.2. Công thức Item-CF ở Chương II không khớp cài đặt `src/itemcf.py`
- **Vị trí:** `docs/report/report.tex` (Mục II.3.2, dòng 375–385; `report.pdf` trang 6 / PDF trang 14).
- **Nội dung hiện tại:** Viết độ tương đồng cosine trên điểm thô $r_{ui}$:
  $$\text{sim}(i, j) = \frac{\sum_u r_{ui} r_{uj}}{\sqrt{\sum_u r_{ui}^2}\sqrt{\sum_u r_{uj}^2}}$$
  và mẫu số $\sum_{j \in N(i)} |\text{sim}(i, j)|$.
- **Thực tế trong `src/itemcf.py` (dòng 55–138):**
  - Dùng **Adjusted Cosine** (trừ trung bình theo người dùng: $\tilde r_{ui} = r_{ui} - \bar r_u$).
  - Chỉ giữ các láng giềng có **$\text{sim}(i, j) > 0$** và có tối thiểu **`min_common_users = 2`** người dùng chấm chung trước khi chọn top `k_neighbors = 20`.
  - Khi không có láng giềng khớp lịch sử user, mô hình fallback theo thứ tự `item_mean → user_mean → global_mean`.
- **Cách sửa đề xuất:** Đổi công thức Mục II.3.2 sang **Adjusted Cosine** ($\tilde r_{ui} = r_{ui} - \bar r_u$), bổ sung điều kiện $\text{sim}(i, j) > 0$, ít nhất 2 người dùng chấm chung, và ghi rõ cơ chế fallback.

### P0.3. Sai số lượng ca kiểm thử `pytest` và số tệp kiểm thử
- **Vị trí:** `docs/report/report.tex` (Mục I.1.3, dòng 257 / trang 2 và Mục VII.4, dòng 1020 / trang 28).
- **Nội dung hiện tại:** Ghi **`177 ca kiểm thử pytest`** và **`177 ca trong 21 tệp`**.
- **Thực tế trong repo:**
  - Số tệp kiểm thử (`tests/test_*.py`): **20 tệp** (không phải 21).
  - Số ca kiểm thử thu thập bởi `pytest --collect-only -q`: **201 ca** (chạy thực tế: **198 passed, 3 skipped** khi môi trường không cài `numba`; `docs/milestone3_qa_signoff.md` cũng ghi **198 passed**).
- **Cách sửa đề xuất:** Sửa đồng nhất thành **201 ca kiểm thử trong 20 tệp** (hoặc **198 ca đạt** kèm chú thích 3 ca tối ưu `numba` tự bỏ qua nếu không cài `numba`), đồng bộ với slide và biên bản QA.

### P0.4. Mâu thuẫn số nhóm mô hình ở Mục VI.1
- **Vị trí:** `docs/report/report.tex` (Mục VI.1, dòng 689; `report.pdf` trang 18 / PDF trang 26).
- **Nội dung hiện tại:** *"Dự án so sánh tám mô hình, **chia thành ba nhóm** (Bảng VI.1)."*
- **Thực tế:** Bảng VI.1 ngay bên dưới chỉ chia thành **2 nhóm** (*Không dùng cụm* và *Dùng cụm*).
- **Cách sửa đề xuất:** Sửa thành *"chia thành hai nhóm"* hoặc tách Bảng VI.1 thành đúng 3 nhóm: *(1) Độ lệch & độ phổ biến cơ sở (Baseline, MostPop)*, *(2) Lọc cộng tác không dùng cụm (Item-CF, Global MF, NCF)*, *(3) Mô hình dùng cụm (Cluster-Aware MF, ClusterBias MF, ClusterPop)*.

### P0.5. Mâu thuẫn kết luận H1 giữa Báo cáo và Kịch bản Demo 3 phút
- **Vị trí:** `docs/report/report.tex` (Bảng I.1 trang 2, Bảng VI.3 trang 20) đối chiếu với `docs/demo_script_3min.md` (dòng 45).
- **Vấn đề:** Báo cáo phát biểu H1 theo chiều âm (*"Cluster-Aware MF kém hơn Global MF"*) nên kết luận **"Ủng hộ"** (hiệu `-0,0086`). Tuy nhiên `docs/demo_script_3min.md` lại ghi **"H1 bác bỏ"**. Ngoài ra, trong Bảng VI.3, việc H1 có hiệu âm (`-0,0086`) nhưng ghi *"Ủng hộ"* trong khi H5 có hiệu âm (`-0,0186`) lại ghi *"Bác bỏ"* dễ gây nhầm lẫn nhanh cho người chấm.
- **Cách sửa đề xuất:**
  1. Cập nhật ngay `docs/demo_script_3min.md` cho khớp báo cáo (*"H1 được ủng hộ: tách cụm làm giảm NDCG@10"*).
  2. Trong Bảng VI.3, ghi rõ `Ủng hộ (kém hơn)` ở dòng H1 để đồng bộ với Slide 9 và tránh hiểu lầm dấu.

### P0.6. Các điểm chưa khớp giữa văn bản, bảng và ảnh chụp giao diện
1. **Chỉ số Hopkins (`0,750` vs `0.7477`):** Văn bản (Tóm tắt, Mục IV.1, VIII.1) ghi `0,750` (trung bình 5 lần lặp trong `models/artifacts/rq1_clustering.json`: `0.7499 ± 0.0043`), trong khi ảnh `Hình VII.2` (`demo_eda.png`, trang 29) hiển thị `H = 0.7477` (1 lần chạy `random_state=42` từ `src/generate_v1_extras.py`). → **Bổ sung 1 câu chú thích** dưới Mục IV.1 hoặc Hình VII.2 để giải thích sự chênh lệch làm tròn/lặp mẫu này.
2. **Ví dụ luật Matrix (`Lift 1,55` vs `Lift 1,92`):** Mục VII.2.1 (trang 27) lấy ví dụ `"Matrix ⇒ Star Wars IV (Lift 1,55)"`, trong khi ảnh `Hình VII.4` (`demo_recommend.png`, trang 30) ngay sau đó hiển thị **`Matrix, The (1999) ⇒ Terminator 2: Judgment Day (1991) (Lift 1.92×)`**. Hơn nữa cả hai luật này đều thuộc tập luật toàn cục (`global_rules.parquet`), không phải luật riêng Cụm #0. → **Đổi ví dụ trong Mục VII.2.1 sang `Matrix ⇒ Terminator 2 (Lift 1,92)`** (khớp ảnh minh họa) và ghi rõ là luật kết hợp toàn cục khi Cụm #0 không có luật riêng cho `Matrix`.
3. **Thiếu endpoint trong Bảng VII.1 (trang 27):** Backend `api/main.py` có 11 route, nhưng Bảng VII.1 bỏ sót **`GET /users/{id}/history`** (dùng cho tab *Người dùng mẫu*). → Bổ sung vào Bảng VII.1.
4. **Chú thích số lượt đo độ trễ ở Bảng VII.2 (trang 28):** Tiêu đề ghi `(10 lượt mỗi kịch bản)`, nhưng theo `docs/milestone3_qa_signoff.md` dòng 40, dòng cuối (`user_id=4277`, 1.014 phim thích) chỉ đo **5 lượt**; đồng thời số chữ số thập phân không đồng nhất (`3,85 ms` so với `35,1 ms`). → Ghi chú `(10 lượt; riêng kịch bản cuối 5 lượt)` và chuẩn hóa cùng 1 hoặc 2 chữ số thập phân.
5. **RMSE/MAE của MostPop & ClusterPop (`--` vs `0.9771`):** Bảng VI.2 (trang 19) ghi `--` cho RMSE/MAE của 2 mô hình này, nhưng `Hình VII.5` (`demo_models.png`, trang 30) hiện `0.9771 ± 0.0000` / `0.7802 ± 0.0000`. → Thêm ghi chú chân Bảng VI.2: *"MostPop và ClusterPop là mô hình xếp hạng nên để `--`; trên giao diện hiển thị RMSE tham chiếu tính theo điểm trung bình phim (`0,9771`)."*

---

## 3. P1 — Nội dung học thuật & Biểu đồ cần bổ sung / cải thiện

### P1.1. Bảng VI.2 thiếu `± độ lệch chuẩn` dù Mục VI.2 đã cam kết
- **Vị trí:** Mục VI.2 (dòng 725) ghi *"báo cáo trung bình ± độ lệch chuẩn"*, nhưng Bảng VI.2 (trang 19) chỉ có cột giá trị trung bình.
- **Đề xuất:** Bổ sung `± std` (ít nhất cho các cột chính như `RMSE`, `NDCG@10` — hoặc thu nhỏ cỡ chữ `\scriptsize` / trình bày dạng 2 dòng trong ô `mean` / `± std` để giữ vừa khổ A4). Ngoài ra, ở Bảng VI.3 (H1–H5, trang 20), nên:
  - Thêm cột **$p_{\text{Holm}}$** (và có thể thêm `rank-biserial r`) để minh chứng đầy đủ cho kiểm định Wilcoxon + Holm.
  - Ghi KTC 95% của **H2** tới 4 chữ số thập phân (`[-0,0010; +0,00003]` kèm `p_Holm = 0,929`) thay vì `[-0,001; 0,000]` vốn trông dễ nhầm là sát biên 0.

### P1.2. Hoàn thiện công thức, siêu tham số và cơ sở lý thuyết còn khuyết
- **Công thức `ClusterPop` (Mục II.3.1, trang 6):** Hiện chỉ viết tỷ lệ thích thuần túy trong cụm. Thực tế `src/recsys.py` và `src/tune_cluster.py` định nghĩa mô hình pha trộn $s(u,i) = w \cdot \text{share}_c(i) + (1 - w)\cdot \text{share}_{\text{global}}(i)$ với $w \in \{0; 0{,}25; 0{,}5; 0{,}75; 1{,}0\}$ và tập validation chọn $w^* = 1{,}0$. Nên trình bày công thức tổng quát ở Chương II rồi giải thích ở Chương VI vì sao rút gọn về $w = 1{,}0$.
- **Công thức `Baseline` (Mục II.3.1, trang 6):** Nên ghi thêm công thức $b_u = \frac{\sum_{i \in I_u}(r_{ui} - \mu - b_i)}{|I_u| + \beta}$ cho đủ cặp với $b_i$.
- **Thiếu siêu tham số tinh chỉnh ở Mục VI.1 (trang 18):**
  - `Cluster-Aware MF` thiếu `reg = 0,005`.
  - `ClusterBias MF` nên nêu đủ dùng chung cấu hình nền `16 nhân tố, lr = 0,01, reg = 0,005, 14 epoch` và $\lambda_c = 2{,}0$.
  - `NCF` nên bổ sung `lr = 0,001`, `weight_decay = 10^{-4}`, `25 epoch` (đồng bộ `models/artifacts/ncf_timing.json`).
  - Rất nên ghi chú trung thực cảnh báo **`edge_of_grid`** từ `models/artifacts/tuning.json` (`reg = 0,005` nằm ở biên dưới, `lambda_c = 2,0` nằm ở biên trên) — đây là chi tiết học thuật rất đáng điểm cộng.
- **Giải thích `Hopkins` đối chứng `0,688` (Mục II.1.2 / IV.1):** Người đọc quen lý thuyết $H \approx 0{,}5$ cho dữ liệu ngẫu nhiên sẽ thắc mắc tại sao đối chứng xáo trộn lại ra `0,688`. Nên giải thích ngắn trong 2 câu: công thức cài đặt dùng khoảng cách Euclid bậc 1 (không mũ $d = 18$) và phân bố thực tế lệch về các góc của đơn hình 18 chiều, nên so sánh với **đối chứng xáo trộn giữ phân bố biên** (`0,750` vs `0,688`) là cách đánh giá công bằng.
- **Lỗ hổng cơ sở lý thuyết ở Chương II:** Báo cáo có dùng **Chi-square & Cramér's V** (Chương III), **PCA** và **GMM / Agglomerative / DBSCAN** (Chương IV), **Multilingual E5 embedding & TF-IDF** (Chương VII), nhưng Chương II chưa có mô tả ngắn (mỗi kỹ thuật 3–5 dòng là đủ) cho các thành phần này.

### P1.3. Đào sâu phân tích cơ chế ở Chương VI, VII và VIII (đón đầu câu hỏi phản biện)
1. **Giải thích sâu hơn nghịch lý "RMSE tốt nhưng NDCG@10 thấp" (Mục VI.3 & VIII.2):**
   - Bổ sung giải thích rõ về **điểm khác biệt giữa hàm mất mát pointwise MSE trên điểm tường minh và bài toán xếp hạng Top-K** (không có negative sampling, nên các mô hình MF/NCF dự đoán rất sát điểm cho những phim user *đã xem*, nhưng khi chấm trên toàn bộ ~3.600 phim chưa xem dễ bị sai số cực đại đẩy phim ít người xem lên top-10).
   - Giải thích **vì sao Item-CF có Coverage 86,9% và Novelty 4,57 nhưng NDCG@10 chỉ 0,0342**: trong `src/itemcf.py`, ngưỡng `min_common_users = 2` kết hợp dự đoán trung bình trọng số không có shrinkage khiến các phim đuôi dài có ít lượt đánh giá cao dễ đạt điểm dự đoán xấp xỉ 5,0 và chiếm chỗ Top-10.
2. **Đưa kết quả so sánh thước đo khoảng cách vào Chương IV:** Theo `docs/milestone3_qa_signoff.md` và `notebooks/02_clustering.ipynb`, nhóm đã kiểm chứng tương quan cặp giữa các thước đo khoảng cách (`Cosine` vs `Euclid L1` có Spearman $\rho = 0{,}9429$, trong khi `Pearson = 0,8554` và `Jaccard = 0,5506`), nhưng báo cáo chưa đưa phát hiện rất hay này vào Mục IV.3.
3. **Mô tả định lượng hơn cơ chế chấm điểm trong Chương VII (`api/main.py`):** Hiện Mục VII.2.1–VII.2.3 chỉ mô tả bằng lời khá sơ lược. Nên thêm 2 công thức trọng số thực tế đang chạy:
   - Cold-Start MovieLens (`cluster`): $0{,}38\,\text{genre} + 0{,}27\,\text{latent} + 0{,}18\,\text{quality} + 0{,}17\,\text{cluster\_pop}$ (pha hồ sơ `80% cá nhân + 20% tâm cụm`, cộng tối đa `+0,04` từ luật FP-Growth, trừ phạt rò rỉ Horror).
   - TMDB cá nhân hóa: $0{,}40\,\text{semantic} + 0{,}25\,\text{genre} + 0{,}15\,\text{lang} + 0{,}12\,\text{quality} + 0{,}08\,\text{pop}$ kèm **Mean + Max pooling (`0,55 / 0,45`)** trên embedding `multilingual-e5-small` đã mean-center và điểm chất lượng Bayesian.

### P1.4. Bổ sung 2 mục chuẩn của báo cáo đồ án (UET – AIT3003)
- **Bảng phân công công việc và tỷ lệ đóng góp của 5 thành viên:** Bìa báo cáo có 5 thành viên nhưng toàn văn chưa có bảng phân công nhiệm vụ (EDA, phân cụm, luật kết hợp, MF & Cluster signals, Item-CF & NCF, MMR & Embedding, Backend/Frontend, Báo cáo/Slide).
- **Danh mục chữ viết tắt (sau Danh mục bảng):** Liệt kê ngắn các ký hiệu xuất hiện dày đặc (`ARI`, `API`, `DB`, `EDA`, `GMM`, `ILD`, `KTC`, `MAE`, `MF`, `MMR`, `NCF`, `NDCG`, `PCA`, `RMSE`, `RQ`, `SGD`, `TMDB`).

### P1.5. Cải thiện trực quan 5 biểu đồ (`docs/report/make_figures.py`) và ảnh chụp UI
| Hình | Trang PDF | Vấn đề nhìn thấy trực tiếp trên PDF | Đề xuất sửa |
|---|---|---|---|
| **Hình VI.4** (`cold_start.pdf`) | tr. 23 (PDF 31) | **Hộp legend đè trực tiếp lên 2 đường `Hồ sơ cụm` và `Phổ biến trong cụm`** | Đặt legend xuống dưới khung hình (`bbox_to_anchor=(0.5, -0.22)`) hoặc hạ `ylim` xuống `0.36` và đặt `loc="lower left"` |
| **Hình VI.6** (`mmr_tradeoff.pdf`) | tr. 25 (PDF 33) | Nhãn `λ=1.00` (trái) **đè lên đường đỏ**; nhãn `λ=0.50` (phải) chạm mép khung | Tùy chỉnh `xytext` theo từng điểm (VD `λ=1.00` đặt phía dưới-phải `(4, -10)`) và nới `xlim` thêm ~8% |
| **Hình IV.1** (`k_selection.pdf`) | tr. 13 (PDF 21) | Nhãn trục y giữa hai subplot (`Davies-Bouldin` và `Cụm nhỏ nhất`) nằm sát nhau | Tăng `wspace` (`fig.subplots_adjust(wspace=0.42)` hoặc `constrained_layout=True`) |
| **Hình VI.1** (`model_comparison.pdf`) | tr. 19 (PDF 27) | `Baseline (0.0727)` nằm dưới cùng, dưới cả `Item-CF (0.0342)` và `NCF (0.0499)` nên không đơn điệu | Sắp xếp lại danh sách `order` tăng dần theo `NDCG@10` (`itemcf, ncf, baseline, cluster_aware_mf, ...`) |
| **Hình IV.2** (`pca_clusters.pdf`) | tr. 15 (PDF 23) | Trục `PC1`, `PC2` thiếu `% phương sai giải thích`; chưa giải thích lý do chỉ vẽ mẫu 744/6.040 user | In thêm `(XX.X%)` lên nhãn trục PC1/PC2 và thêm 1 câu giải thích về tập mẫu phân tầng 744 user |
| **Hình VII.2–VII.5** (UI) | tr. 29–30 (PDF 37–38) | Chưa có ảnh **Tab 3 (Luật kết hợp)** và chưa có ảnh **khối TMDB (Phim Việt / chiếu rạp)** | Chụp bổ sung phần khối TMDB (hoặc chụp kịch bản đa gu / Kids Guard) vì đây là điểm nhấn của Chương VII |

---

## 4. P2 — Dàn trang LaTeX, vệ sinh mã nguồn & tài liệu tham khảo

1. **Xử lý các trang bị cô nhi / trống quá nhiều trong `report.pdf`:**
   - **Trang v (PDF trang 6):** Mục lục bị tràn chỉ **6 dòng** sang trang thứ 3 (85% trang trắng). → Giảm nhẹ `\cftbeforechapskip` (VD `4pt`) hoặc đặt `\setcounter{tocdepth}{1}` để Mục lục nằm gọn trong 2 trang.
   - **Trang 9 (PDF trang 17):** Chỉ **4 dòng cuối** của Mục II.5 tràn sang trang 9 (90% trang trắng). → Nguyên nhân chính là lệnh `\vspace{0.5cm}` được chèn thủ công sau hầu hết mọi `\subsection{...}` trong Chương I–VII (gây khoảng cách lớn bất thường giữa tiêu đề mục con và đoạn văn, trong khi `\section` không có). Xóa toàn bộ `\vspace{0.5cm}` thủ công sau `\subsection` (nếu cần thì chỉnh chuẩn bằng gói `titlesec`) sẽ vừa đều đẹp hơn, vừa kéo gọn 4 dòng này về trang 8.
   - **Trang 29–30 (PDF trang 37–38):** 4 ảnh giao diện của Mục VII.3 dùng `\begin{figure}[p]` nên bị đẩy ra **sau** Mục VII.4 (trang 28), làm đứt mạch đọc. → Chèn `\clearpage` trước `\section{Hiệu năng và kiểm thử}` hoặc đặt 2 hình gọn trong Mục VII.3 trước khi sang Mục VII.4.
2. **Sửa lỗi ngắt từ xấu do `xurl` trong `\path{...}`:**
   - Trang 18 (dòng 714): `src/tune_cluster.py` bị ngắt thành `sr` / `c/tune_cluster.py`.
   - Trang 27 (dòng 960): `vn_embeddings.npy` bị ngắt thành `vn_embedding` / `s.npy`.
   - → Bọc `\mbox{\texttt{...}}` hoặc thay `xurl` bằng `url` (chỉ ngắt tại `/`, `.`, `_`) để không bao giờ cắt đôi chữ cái thường.
3. **Liên kết `localhost` trong PDF:** Trang 26 (dòng 922) dùng `\url{http://127.0.0.1:8000}` tạo đường link xanh có thể bấm vào địa chỉ cục bộ. Nên đổi sang `\texttt{http://127.0.0.1:8000}`.
4. **Chuẩn hóa dấu thập phân trong mã nguồn:** Trong văn xuôi tiếng Việt dùng dấu phẩy (`0,01`) là đúng chuẩn, nhưng bên trong `\code{...}` nên dùng dấu chấm theo cú pháp Python (`\code{lr = 0.01}`, `\code{reg = 0.005}`) thay vì `\code{lr = 0,01}`.
5. **Vệ sinh file & bình luận LaTeX:**
   - Sửa bình luận đánh số chương bị lệch trong `report.tex` (hiện Chương V ghi `% CHƯƠNG IV`, Chương VI ghi `% CHƯƠNG V`, Chương VII ghi `% CHƯƠNG VI`, Chương VIII ghi `% CHƯƠNG VII`).
   - Dọn file ảnh thừa `docs/report/figures/cluster_sizes.pdf` (được `make_figures.py` tạo ra nhưng không hề chèn vào báo cáo) hoặc chèn vào Mục IV.4 nếu thấy cần thiết.
   - Xóa macro `\TODO` không còn dùng trước khi nộp bản cuối.
6. **Chuẩn hóa Tài liệu tham khảo (trang 33–34):**
   - Đồng nhất quy tắc liệt kê tác giả (hiện `[13]`, `[15]` ghi đủ 6 tác giả trong khi `[19]`, `[21]` dùng `et al.`).
   - Bổ sung số trang cho các bài báo hội nghị `[8]` (SIGMOD 1993: 207–216), `[10]` (SIGMOD 2000: 1–12), `[11]` (WWW 2001: 285–295), `[13]` (WWW 2017: 173–182), `[14]` (SIGIR 1998: 335–336).
   - Bổ sung thông tin tổ chức/năm/ngày truy cập cho các tài liệu web `[2]` (TMDB), `[22]` (FastAPI), `[23]` (Next.js).

---

## 5. Checklist ưu tiên thực hiện nhanh

- [ ] Sửa 6 lỗi **P0** (`n_init = 10` vs `50`, công thức Adjusted Cosine Item-CF, `201`/`198` test trong 20 tệp, "hai nhóm" ở Bảng VI.1, đồng bộ H1 với `demo_script_3min.md`, đồng bộ Hopkins/Matrix/endpoint/latency/footnote RMSE).
- [ ] Bổ sung `± std` vào Bảng VI.2, cột `p_Holm` vào Bảng VI.3, siêu tham số còn thiếu ở Mục VI.1, bảng phân công thành viên và danh mục chữ viết tắt.
- [ ] Sửa `docs/report/make_figures.py` cho 4 biểu đồ (`cold_start`, `mmr_tradeoff`, `k_selection`, `model_comparison`) rồi chạy lại để cập nhật đồng thời cho cả báo cáo và slide.
- [ ] Xóa `\vspace{0.5cm}` thủ công sau `\subsection`, xử lý trang cô nhi (trang v, trang 9), sửa ngắt từ `\path`, và đặt ảnh Mục VII.3 trước Mục VII.4.
- [ ] Biên dịch lại 2 lần bằng `xelatex report.tex` và kiểm tra lại toàn bộ liên kết chéo + mục lục.
