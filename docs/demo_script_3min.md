# Bảng Thao Tác Demo Nhanh — MovieSeg (3 phút · 100% Offline)

Khởi chạy trước giờ trình bày bằng 1 lệnh tại `f:\movieseg` (tự dùng bản build `.next` có sẵn để mở tức thì không cần biên dịch):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

Mở `http://localhost:3000`, kiểm tra chấm xanh **Online** ở góc trên bên phải rồi đi lần lượt 7 bước dưới đây:

---

### 1. Tab 1 — Khám phá dữ liệu (~20 giây)
- **Chọn gì / Thao tác:** Mở sẵn Tab **Khám phá dữ liệu**, chỉ 4 thẻ KPI (`699,288 / 1,000,209` lượt đánh giá · `6,040` người dùng · `3,883` phim · độ thưa tập train `97.02%`, toàn tập `95.74%`) và phần giải thích Hopkins.
- **Nói gì:** *"Nhóm chia cố định train/val/test `70/10/20` theo seed `42` để tránh rò rỉ dữ liệu. Tính trên không gian simplex thay vì hình hộp bao cho chỉ số Hopkins thực tế `0.750` (nhỉnh hơn đối chứng xáo trộn `0.688`), cho thấy dữ liệu có cấu trúc cụm nhưng mức độ tách biệt tự nhiên tương đối nhẹ."*
- **Kết luận gì:** Ma trận rất thưa (`95.74%` toàn tập) và cấu trúc cụm thể loại ở mức yếu–trung bình — đây là cơ sở để kiểm chứng trung thực hiệu quả của phân cụm ở các bước sau.

### 2. Tab 2 — Phân khúc khán giả (~25 giây)
- **Chọn gì / Thao tác:** Chuyển sang Tab **Phân khúc khán giả**. Bấm lọc Cụm `#0` (*Action/Sci-Fi*) rồi Cụm `#3` (*Comedy/Drama/Romance*) trên biểu đồ **PCA 2D** và ghim nhanh 1 điểm người dùng.
- **Nói gì:** *"Vector L1 18 thể loại trên tập train được K-Means (`k = 5`, `Silhouette = 0.191`) chia thành 5 phân khúc dễ diễn giải về gu phim và có liên hệ có ý nghĩa thống kê với giới tính, tuổi và nghề nghiệp, dù ranh giới giữa các cụm có sự giao thoa (ARI trung bình giữa thuật toán ở mức thấp–trung bình)."*
- **Kết luận gì:** Trả lời **RQ1** một cách trung thực — phân cụm bắt được cấu trúc xu hướng có ý nghĩa diễn giải, không thổi phồng độ tách rời.

### 3. Tab 3 — Luật kết hợp (~20 giây)
- **Chọn gì / Thao tác:** Chuyển sang Tab **Luật kết hợp**. Chuyển phạm vi từ **Toàn cục** sang **Cụm #0** (hoặc **Cụm #4**), chỉ nhanh cột `Lift` / `Support`.
- **Nói gì:** *"FP-Growth khai phá các cặp phim và thể loại hay được chấm `>= 4` sao cùng nhau. Trên giỏ nhiều chiều (`3,482` phim ở `min_support = 0.05`), FP-Growth an toàn bộ nhớ vượt trội (~`88.5 MB` so với `~1.24 GB` của Apriori). Khi kiểm soát thêm số lượt tối thiểu (`>= 20` người) để tránh nhiễu cụm nhỏ, nhiều luật đặc thù cụm vẫn giữ chênh lệch Lift rõ rệt và dùng giải thích lý do ở Tab 4."*
- **Kết luận gì:** Trả lời **RQ2** — phân cụm giúp phát hiện các mẫu đồng sở thích riêng theo từng nhóm gu.

### 4. Tab 4 — TC1: Phim kinh điển & Luật kết hợp (`Matrix, The (1999)`) (~20 giây)
- **Chọn gì / Thao tác:** Chuyển sang Tab **Gợi ý phim** (`Chọn phim yêu thích`). Gõ `Matrix`, chọn **Matrix, The (1999)** (`MovieLens`), bấm **"Nhận gợi ý phim"**.
- **Nói gì:** *"Hệ thống gán đúng về Cụm `#0` (*Action/Sci-Fi*). Khối MovieLens gợi ý chuẩn gu (*Terminator 2*, *Aliens*, *Terminator*) kèm lý do luật kết hợp từ `Matrix -> Star Wars IV (lift 1.55)`. Khối TMDB bên dưới nối tiếp tự nhiên với *Ma Trận: Tái Lập (2003)*, *Tenet*, *Minority Report* và chặn lặp cả series."*
- **Kết luận gì:** Kết nối mạch lạc phân cụm + luật kết hợp trên MovieLens với phim chiếu rạp hiện đại trên TMDB.

### 5. Tab 4 — TC2: An toàn nội dung Kids (`Toy Story (1995)`) & Đa gu (`Your Name + Get Out + Mai + Mad Max`) (~25 giây)
- **Chọn gì / Thao tác:**
  - *Nhanh (Kids):* Bấm **Xóa tất cả**, chọn **Toy Story (1995)**, bấm nhận gợi ý và lọc **Sắp chiếu** bên TMDB → lọc còn đúng `2/2` phim an toàn, ẩn nút Xem thêm; MovieLens trả toàn phim `Children's`.
  - *Đa gu hỗn hợp:* Chọn **Tên Cậu Là Gì? (`Your Name`) + `Get Out` + `Mai (2024)` + `Mad Max`**, bấm nhận gợi ý ở **Cân bằng (`0.75`)** rồi thử **Tắt MMR (`1.0`)**.
- **Nói gì:** *"Với hồ sơ thiếu nhi, Kids Guard lọc sạch phim kinh dị và phim người lớn trên cả hai kho. Với hồ sơ pha trộn 4 gu đối nghịch, Mean+Max pooling kết hợp MMR chia slot bảo đảm khối TMDB vẫn giữ đủ cả phim Việt, Anime và Kinh dị thay vì bị một thể loại nuốt mất."*
- **Kết luận gì:** Xử lý tốt các tình huống thực tế khó như an toàn trẻ em, gu hỗn hợp và cân bằng đa dạng bằng MMR.

### 6. Tab 4 — TC3: Người dùng hiện có & Phân trang ổn định (~20 giây)
- **Chọn gì / Thao tác:** Chuyển sang **Người dùng mẫu**, bấm `#42`, đổi nhanh giữa `Cluster-Aware MF` và `ClusterPop`, bấm **"Xem thêm 10 phim"**.
- **Nói gì:** *"Hệ thống tự động loại toàn bộ phim người dùng đã chấm ở cả `train + val` giống hệt quy trình đánh giá offline, giữ nguyên thứ tự top-10 ban đầu khi mở rộng dưới MMR, và trả về trong vài chục mili-giây."*
- **Kết luận gì:** Đảm bảo tính nhất quán giữa đánh giá thực nghiệm và phục vụ trực tuyến.

### 7. Tab 5 — So sánh thực nghiệm 8 mô hình (~25 giây)
- **Chọn gì / Thao tác:** Chuyển sang Tab **So sánh mô hình**, chỉ 3 thẻ KPI (`Global MF` RMSE `0.8809` · `ClusterPop` NDCG@10 `0.2161` · `Item-CF` Độ bao phủ `86.86%`) và bảng `trung bình ± độ lệch chuẩn`.
- **Nói gì:** *"Qua 3 seed trên `6,017` người dùng test: tách cụm MF (`Cluster-Aware MF`, `NDCG@10 = 0.0885`) không thắng `Global MF` (`0.0971`) vì chia cụm làm tăng độ thưa cục bộ (**H1 bác bỏ**). Nhưng dùng cụm làm tín hiệu độ phổ biến (`ClusterPop`, `0.2161`) thắng rõ rệt `MostPop` (`0.1784`, **H3 ủng hộ**) — kết quả này giữ nguyên ngay cả khi thử ở `k = 3` (`0.2130` vs `0.1784`). Ở bài toán người dùng mới (**H5**), `personal_profile` (`0.4592`) thắng `cluster_profile` (`0.4406`), còn ở phim mới chưa có đánh giá (**H4**), hồ sơ cụm (`0.0747`) vượt trội hồ sơ toàn cục (`0.0310`) — chính là cơ sở cho tính năng gợi ý phim Việt/chiếu rạp vừa demo."*
- **Kết luận gì:** Trả lời trọn vẹn **RQ3** một cách khách quan, giải thích rõ khi nào cụm không nên tách cứng mô hình mà nên dùng làm tín hiệu bổ trợ hoặc suy đoán cho item mới.
