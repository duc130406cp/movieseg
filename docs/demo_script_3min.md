# Bảng Thao Tác Demo Nhanh — MovieSeg (3 phút · 100% Offline)

Khởi chạy trước giờ trình bày bằng 1 lệnh tại `f:\movieseg`:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

Mở `http://localhost:3000`, kiểm tra chấm xanh **Online** ở góc trên bên phải rồi đi lần lượt 7 bước dưới đây:

---

### 1. Tab 1 — Khám phá dữ liệu (~20 giây)
- **Chọn gì / Thao tác:** Mở sẵn Tab **Khám phá dữ liệu**, lướt nhanh 4 thẻ KPI (`699,288 / 1,000,209` lượt đánh giá · `6,040` người dùng · `3,883` phim · độ thưa `97.02%`) và mục Hopkins.
- **Nói gì:** *"Nhóm chia train/val/test cố định `70/10/20` theo seed `42` ngay từ đầu để không rò rỉ dữ liệu. Chỉ số Hopkins tính trên không gian simplex đạt `0.750` (cao hơn đối chứng xáo trộn `0.688`), xác nhận dữ liệu sở thích thể loại có cấu trúc cụm thực sự."*
- **Kết luận gì:** Tập dữ liệu rất thưa (`97.02%`) và phân hóa gu rõ ràng, phù hợp để thử nghiệm phân cụm trước khi gợi ý.

### 2. Tab 2 — Phân khúc khán giả (~25 giây)
- **Chọn gì / Thao tác:** Chuyển sang Tab **Phân khúc khán giả**. Bấm lọc Cụm `#0` (*Action/Sci-Fi*) rồi Cụm `#3` (*Comedy/Drama/Romance*) trên biểu đồ **PCA 2D** và bấm ghim 1 điểm người dùng.
- **Nói gì:** *"Vector L1 18 thể loại trên tập train được phân cụm K-Means thành 5 nhóm khán giả có cơ cấu gu khác biệt và tương quan có ý nghĩa với nhân khẩu học (giới tính, tuổi, nghề nghiệp)."*
- **Kết luận gì:** Trả lời xong **RQ1** — khán giả tách được thành các phân khúc rõ nét, có ý nghĩa diễn giải.

### 3. Tab 3 — Luật kết hợp (~20 giây)
- **Chọn gì / Thao tác:** Chuyển sang Tab **Luật kết hợp**. Chuyển bộ lọc phạm vi từ **Toàn cục** sang **Cụm #0** (hoặc **Cụm #4**), chỉ nhanh cột `Lift` / `Support`.
- **Nói gì:** *"FP-Growth khai phá các cặp phim và thể loại hay được chấm `>= 4` sao cùng nhau. Luật trong từng cụm khác biệt rõ so với luật toàn cục và được nối thẳng sang Tab 4 để giải thích lý do gợi ý."*
- **Kết luận gì:** Trả lời xong **RQ2** — phân cụm giúp phát hiện các mẫu đồng sở thích đặc thù từng nhóm.

### 4. Tab 4 — TC1: Kids & An toàn nội dung (Cold-Start) (~20 giây)
- **Chọn gì / Thao tác:** Chuyển sang Tab **Gợi ý phim** (`Người dùng mới`). Gõ `Toy Story`, chọn **Toy Story (1995)** (`MovieLens`), giữ **Cân bằng (`λ = 0.75`)**, bấm **"Nhận gợi ý phim"**. Ở khối TMDB bên dưới, bấm lọc **Sắp chiếu**.
- **Nói gì:** *"Hệ thống gán đúng về Cụm `#3` và áp dụng Kids Guard nghiêm ngặt: danh sách MovieLens trả toàn phim thiếu nhi (*Toy Story 2*, *A Bug's Life*, *Chicken Run*...), không lọt phim người lớn; còn bên TMDB `Sắp chiếu` tự động lọc còn đúng `2/2` phim an toàn, loại bỏ hoàn toàn phim kinh dị và ẩn nút Xem thêm."*
- **Kết luận gì:** Cold-Start nhận diện gu trẻ em chính xác và bảo đảm an toàn nội dung trên cả 2 kho dữ liệu.

### 5. Tab 4 — TC2: Gu hỗn hợp 2 kho (`MovieLens + TMDB`) & Phim Việt (~25 giây)
- **Chọn gì / Thao tác:** Giữ nguyên **Toy Story (1995)**, gõ `Mai` chọn thêm **Mai (2024)** (`VN`), bấm **"Nhận gợi ý phim"**. Chỉ vào khối **Phim Việt và phim chiếu rạp (TMDB)** ở bên dưới, bấm thử **Đang chiếu** rồi quay lại **Tất cả**.
- **Nói gì:** *"Khi chọn trộn phim cũ trên MovieLens và phim Việt trên TMDB, hệ thống tách minh bạch 2 khối kết quả: khối TMDB dùng embedding đa ngôn ngữ kết hợp Mean+Max pooling nên vẫn giữ đồng thời cả phim Việt (*Để Mai Tính*, *Thưa mẹ con đi*) lẫn phim hoạt hình (*Câu Chuyện Đồ Chơi 3*, *Klaus*) thay vì bị nghiêng hẳn về một phía."*
- **Kết luận gì:** Giải quyết được nhược điểm MovieLens chỉ có phim tới năm 2000 và giữ cân bằng đa sở thích khi chạy offline 100%.

### 6. Tab 4 — TC3 & TC4: Đối chứng MMR & Người dùng hiện có (~30 giây)
- **Chọn gì / Thao tác:**
  - *TC3:* Bấm **"Xóa tất cả"**, gõ `Hành Tinh Cát` chọn **Hành Tinh Cát (2021)** (`Dune`), bấm **"Nhận gợi ý phim"**. Chuyển qua lại giữa **Tắt MMR (`1.0`)** và **Cân bằng (`0.75`)** / **Đa dạng (`0.55`)**.
  - *TC4:* Chuyển sang **Người dùng hiện có**, bấm mẫu `#42`, đổi nhanh `Cluster-Aware MF` ↔ `ClusterPop` và bấm **"Xem thêm 10 phim"**.
- **Nói gì:** *"Ở chế độ Tắt MMR, kết quả dễ gom nhiều phần liên tiếp của cùng series Dune; bật Cân bằng (`0.75`) giúp tách loạt phim và tăng độ đa dạng nhưng vẫn giữ ổn định thứ tự top-10 khi bấm Xem thêm 10 phim."*
- **Kết luận gì:** Hậu xử lý MMR kiểm soát được đánh đổi giữa độ liên quan và độ đa dạng trong vài chục mili-giây.

### 7. Tab 5 — So sánh thực nghiệm 8 mô hình (~25 giây)
- **Chọn gì / Thao tác:** Chuyển sang Tab **So sánh mô hình**, chỉ 3 thẻ KPI nổi bật (`Global MF` RMSE `0.8809` · `ClusterPop` NDCG@10 `0.2161` · `Item-CF` Độ bao phủ `86.86%`) và bảng `trung bình ± độ lệch chuẩn`.
- **Nói gì:** *"Qua 3 seed trên `6,017` người dùng test: `Cluster-Aware MF` không thắng `Global MF` về `RMSE` vì tách cụm làm tăng độ thưa cục bộ (`0.9044` vs `0.8809`), nhưng tín hiệu cụm lại thắng rất rõ ở `ClusterPop` (`NDCG@10 = 0.2161`), Cold-Start (`H5`) và đặc biệt ở bài toán Phim mới chưa có đánh giá (`H4`: `NDCG@10` tăng từ `0.0310` lên `0.0747` — gấp `2.4` lần)."*
- **Kết luận gì:** Chốt **RQ3** một cách trung thực và gắn trực tiếp kết quả nghiên cứu **H4/H5** với phần ứng dụng demo ở Tab 4.
