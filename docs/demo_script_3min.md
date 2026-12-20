# Kịch Bản Demo Nhanh — MovieSeg (3 phút · 100% Offline)

Khởi chạy từ `f:\movieseg` (dùng bản `.next` có sẵn):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

Mở `http://localhost:3000`, kiểm tra chấm xanh **Online** ở góc phải rồi đi 7 bước sau:

### 1. Tab 1 — Khám phá dữ liệu (~20s)
- **Thao tác:** Chỉ 4 thẻ KPI (`699,288 / 1,000,209` lượt · `6,040` user · `3,883` phim · độ thưa train `97.02%`, toàn tập `95.74%`) và phần Hopkins.
- **Nói:** *"Nhóm chia cố định train/val/test `70/10/20` (seed `42`) tránh rò rỉ dữ liệu. Tính trên simplex cho Hopkins thật `0.750` (so với đối chứng `0.688`) — có cấu trúc cụm nhưng tách biệt nhẹ."*
- **Kết luận:** Ma trận thưa (`95.74%`) và cụm thể loại ở mức yếu–trung bình.

### 2. Tab 2 — Phân khúc khán giả (~25s)
- **Thao tác:** Lọc Cụm `#0` (*Action/Sci-Fi*) rồi Cụm `#3` (*Comedy/Romance*) trên **PCA 2D**, ghim nhanh 1 điểm.
- **Nói:** *"K-Means (`k = 5`, `Silhouette = 0.191`) chia vector L1 18 thể loại thành 5 nhóm gu rõ nghĩa và liên hệ có ý nghĩa thống kê với nhân khẩu học, dù ranh giới cụm giao thoa (ARI mức thấp–trung bình)."*
- **Kết luận (RQ1):** Phân cụm bắt được xu hướng diễn giải tốt nhưng không thổi phồng độ tách rời.

### 3. Tab 3 — Luật kết hợp (~20s)
- **Thao tác:** Đổi phạm vi **Toàn cục** → **Cụm #0** (hoặc **#4**), chỉ cột `Lift` / `Support`.
- **Nói:** *"FP-Growth tìm các phim/thể loại cùng được chấm `>= 4` sao. Trên giỏ `3,482` phim (`min_support = 0.05`), FP-Growth tốn `~93.6 MB` RAM so với `~1.24 GB` của Apriori. Khi siết thêm tối thiểu `>= 20` người để lọc nhiễu cụm nhỏ, nhiều luật đặc thù vẫn giữ Lift cao để giải thích ở Tab 4."*
- **Kết luận (RQ2):** Phát hiện mẫu đồng sở thích đặc thù theo từng nhóm gu.

### 4. Tab 4 — TC1: Phim kinh điển & Luật kết hợp (`Matrix, The (1999)`) (~20s)
- **Thao tác:** Gõ `Matrix`, chọn **Matrix, The (1999)** (`MovieLens`), bấm **"Nhận gợi ý phim"**.
- **Nói:** *"Hệ thống gán đúng Cụm `#0`. Khối MovieLens trả *Terminator 2*, *Aliens*, *Terminator* kèm lý do luật kết hợp toàn cục `Matrix -> Terminator 2 (lift 1.92)` (Cụm `#0` không có luật riêng bắt đầu từ Matrix). Khối TMDB nối tiếp bằng *Ma Trận: Tái Lập*, *Tenet*, *Minority Report* và chặn lặp cả series."*
- **Kết luận:** Kết nối phân cụm + luật MovieLens với phim TMDB hiện đại.

### 5. Tab 4 — TC2: Kids Guard (`Toy Story`) & Đa gu (`Your Name + Get Out + Mai + Mad Max`) (~25s)
- **Thao tác:**
  - *Kids:* Bấm **Xóa tất cả**, chọn **Toy Story (1995)**, lọc **Sắp chiếu** bên TMDB → còn `2/2` phim gia đình qua bộ lọc, ẩn *Xem thêm*; MovieLens trả toàn phim `Children's`.
  - *Đa gu:* Chọn **Tên Cậu Là Gì? + `Get Out` + `Mai (2024)` + `Mad Max`**, thử **Cân bằng (`0.75`)** rồi **Tắt MMR (`1.0`)**.
- **Nói:** *"Kids Guard ưu tiên phim gia đình và loại các thể loại như kinh dị, giật gân theo nhãn thể loại — chưa phải bộ lọc độ tuổi, vì dữ liệu chưa có phân loại độ tuổi. Với 4 gu đối nghịch, Mean+Max pooling + MMR chia slot giữ đủ phim Việt, Anime và Kinh dị thay vì bị một nhánh nuốt mất."*
- **Kết luận:** Ưu tiên phim gia đình khi gu là phim thiếu nhi, đa gu và cân bằng đa dạng MMR.

### 6. Tab 4 — TC3: Người dùng hiện có & Phân trang (~20s)
- **Thao tác:** Tab **Người dùng mẫu**, chọn `#42`, đổi giữa `Cluster-Aware MF` và `ClusterPop`, bấm **"Xem thêm 10 phim"**.
- **Nói:** *"API loại toàn bộ phim đã chấm ở `train + val` khớp đánh giá offline, giữ nguyên thứ tự top-10 khi mở rộng dưới MMR và phản hồi trong vài chục ms."*
- **Kết luận:** Đồng bộ hoàn toàn giữa đánh giá offline và phục vụ trực tuyến.

### 7. Tab 5 — So sánh 8 mô hình (~25s)
- **Thao tác:** Chỉ 3 thẻ KPI (`Global MF` RMSE `0.8809` · `ClusterPop` NDCG@10 `0.2161` · `Item-CF` Độ bao phủ `86.86%`) và bảng `mean ± std`.
- **Nói:** *"Trên `6,017` user test qua 3 seed: tách cụm MF (`0.0885`) kém `Global MF` (`0.0971`) do tăng độ thưa — đúng như dự đoán (**H1 được ủng hộ: tách cụm làm giảm NDCG@10**); nhưng dùng cụm làm tín hiệu độ phổ biến (`ClusterPop`, `0.2161`) thắng rõ `MostPop` (`0.1784`, **H3 ủng hộ**) và giữ nguyên ở `k = 3` (`0.2130` vs `0.1784`). Với user mới (**H5**), `personal_profile` (`0.4592`) thắng `cluster_profile` (`0.4406`); còn ở phim mới chưa có rating (**H4**), hồ sơ cụm (`0.0747`) vượt xa hồ sơ toàn cục (`0.0310`) — chính là cơ sở cho khối TMDB vừa demo."*
- **Kết luận (RQ3):** Cụm không nên tách cứng mô hình mà nên dùng làm tín hiệu bổ trợ và suy đoán cho item mới.
