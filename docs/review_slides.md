# Review slide MovieSeg và đề xuất cho buổi bảo vệ

Bản rà soát ngày 20/12/2026, commit `e06816d`. Đã xem [PDF 20 trang](slides/main.pdf), đối chiếu [nguồn Beamer](slides/main.tex), [kịch bản 3 phút](demo_script_3min.md), [biên bản QA](milestone3_qa_signoff.md), mã giao diện, API và kết quả thực nghiệm. Số 1–16 là trang chính, A–D là bốn trang phụ lục. [Review báo cáo](review_report.md) có phương pháp kiểm tra và đề xuất sửa code chi tiết.

## 1. Thông điệp nên giữ

**Đưa mức tăng 21,1% và ngoại lệ Horror thành hai điểm người nghe nhớ sau buổi bảo vệ.** ClusterPop dẫn đầu về xếp hạng, còn tách MF theo cụm làm giảm điểm trung bình nhưng đem lại lợi ích lớn cho một nhóm nhỏ. Câu chuyện này trả lời cả “dùng cụm thế nào” lẫn “ai được lợi”.

Bản mới đã có tên đề tài, thông tin trường, sáu phần, bảng kiểm định, ảnh cận cảnh, mã QR và bốn trang dự phòng. Các thanh NDCG@10 đã xếp đúng thứ tự. Không cần thêm slide chính. Nên dành thời gian cho một ví dụ cụ thể và giải thích giới hạn của kết quả.

**Câu mở đầu đề xuất**

> Nếu hai người cùng thích phim hành động, ta nên huấn luyện riêng một mô hình cho họ, hay chỉ cần biết nhóm đó thường thích phim nào? Nhóm em thử cả hai cách trên hơn một triệu lượt đánh giá.

## 2. P0 — Sửa trước khi chiếu

### Slide 12 · Mức đánh đổi của MMR phụ thuộc số ứng viên

Biểu đồ [mmr_tradeoff.png](slides/figures/mmr_tradeoff.png) đúng với [thí nghiệm gốc](../results/mmr_tradeoff.csv) ở seed 0. Câu “NDCG@10 giữ nguyên. Mức mặc định” dễ khiến người nghe áp dụng số đo đó cho danh sách trên web.

| ClusterPop, cùng 6.017 người dùng | NDCG@10 | Đa dạng thể loại |
|---|---:|---:|
| Gốc, λ = 1 | 0,2160 | 0,7110 |
| Thí nghiệm, 40 ứng viên, λ = 0,75 | 0,2164 | 0,7305 |
| Cấu hình web, 150 ứng viên, λ = 0,75 | 0,2059 | 0,7835 |

Dòng cuối được đo bổ sung bằng hàm xử lý API. [Mã đánh giá](../src/eval_mmr.py#L140) và [API](../api/main.py#L1367) lấy số ứng viên khác nhau. ClusterPop dùng điểm theo thứ hạng, nên thay đổi kích thước danh sách làm thay đổi mức phạt tương đối. Giao diện khởi tạo λ = 0,75. Nếu gọi API và bỏ tham số này, giá trị mặc định là 1.

**Sửa ít nhất** bằng cách thêm “40 ứng viên · seed 0” vào tiêu đề hình và thay khung phải bằng câu sau.

> Với 40 ứng viên, λ = 0,75 tăng đa dạng và gần như giữ nguyên NDCG@10. Web dùng 150 ứng viên để phân trang. Ở cấu hình đó, danh sách đa dạng hơn và điểm xếp hạng giảm.

**Nếu chỉnh được hình**, dùng bảng ba dòng trên thay biểu đồ Global MF bên phải. Giữ đường ClusterPop bên trái, đánh dấu ngưỡng λ = 0,75 bắt đầu áp dụng giới hạn series. Đưa công thức sang phụ lục D. Không nối điểm 150 ứng viên vào đường 40 ứng viên.

### Slide 13–14 · Giảm ba cam kết vượt quá dữ liệu hiện có

| Đang trình bày | Cách diễn đạt nên dùng | Căn cứ |
|---|---|---|
| “Loại phim 18+”, “chỉ ra phim an toàn” | “Ưu tiên phim gia đình và lọc theo thể loại khi tất cả phim mồi phù hợp với thiếu nhi.” | [Kids Guard](../api/main.py#L708) chưa có nhãn độ tuổi được xác minh. Nếu không có phim qua bộ lọc chặt, hệ thống có thể nới điều kiện. |
| “Chặn lặp series”, “4 gu được chia suất” | “Hạn chế lặp series và tăng cơ hội xuất hiện của các gu khác nhau.” | [MMR](../src/rerank.py#L348) thưởng nhóm chưa được chọn. Ở λ ≤ 0,75, thông thường tối đa hai phim cùng series, có thể nới khi cạn ứng viên. |
| “100% offline” trong tiêu đề kịch bản | “Tìm kiếm và gợi ý chạy cục bộ sau khi chuẩn bị dữ liệu. Poster có thể hiện chữ viết tắt khi mất mạng.” | [MoviePoster](../ui/src/components/MoviePoster.tsx#L84) tải URL ảnh và có giao diện dự phòng. Danh mục TMDB là bản lưu ngày 11/12/2026. |

**Lỗi hiển thị kiểm chứng được ở trang 13.** [Nguồn slide](slides/main.tex#L406) khai báo sơ đồ TikZ gồm năm nút. Trong PDF đã lưu và bản biên dịch lại hai lượt bằng XeLaTeX, phần thân bắt đầu ngay bằng danh sách “5 tab”, không thấy sơ đồ. Nên thay bằng một dòng văn bản “MovieLens + TMDB → dữ liệu đã xử lý → FastAPI → Next.js”, rút phần bên trái xuống ba ý. Kiểm tra trực tiếp trang 13 sau khi xuất PDF.

### Slide 14 · Tránh nhầm giữa mô hình đánh giá và chế độ người mới

Ảnh có nhãn “Cluster-Aware MF” nhưng [nhánh người mới](../api/main.py#L2075) trộn thể loại, nhân tố ẩn khi có, chất lượng, độ phổ biến và luật. H5 dùng hồ sơ thể loại với độ phổ biến. Hai cách tính này khác với mô hình MF riêng cụm cho người có lịch sử ở slide 8.

**Câu nối trước khi mở web**

> Với người mới, nhóm em dùng các phim vừa chọn để dựng hồ sơ rồi kết hợp thêm tín hiệu cụm. Với người dùng mẫu đã có lịch sử, ta có thể đổi trực tiếp giữa các mô hình vừa so sánh.

Đổi nhãn `cluster` trong [bộ chọn người mới](../ui/src/app/page.tsx#L2155) và tiêu đề kết quả thành “Kết hợp theo cụm”. Giữ “Cluster-Aware MF” cho người dùng mẫu. Trong lúc giao diện chưa đổi, nói rõ sự khác biệt khi chỉ vào ảnh.

## 3. P1 — Góp ý theo từng trang

| Trang | Nhận xét và chỉnh sửa đề xuất |
|---|---|
| 1 | Bìa đủ thông tin. Dùng câu hỏi mở đầu trong 15 giây, không đọc tên toàn bộ công nghệ. |
| 2 | Hộp cuối gom H1 và H2 vào “tách MF”. H2 dùng một MF chung có thêm độ lệch phim theo cụm. Viết “MF riêng hoặc MF chung có thêm tín hiệu cụm · độ phổ biến và phim mới · người dùng mới”. |
| 3 | Thay “Gợi ý luôn loại phim đã có trong train + val” bằng “Khi đánh giá người có lịch sử, loại phim đã chấm trong train và validation”. H5 chỉ loại phim mồi. Ghi “57,5% trên train” để tách khỏi số lượt toàn tập bên trái. |
| 4 | Hai biểu đồ đều có trục tung kép. Tô màu trục cùng màu đường và đánh dấu k = 5. Nói rõ k = 3 có Silhouette cao hơn, k = 5 có Davies–Bouldin thấp nhất và tách được Horror. Với 50 lần khởi tạo, Horror xuất hiện 10/10 lần trên toàn tập nhưng chỉ 6/10 lần trên mẫu con 80%. |
| 5 | Mẫu 744 điểm lấy tối đa 160 người mỗi cụm. Thêm “mẫu phân tầng, xem tỷ lệ ở bảng trái” để người nghe không suy quy mô từ mật độ chấm. Khoảng ARI 0,16–0,26 là các cặp có K-Means. Nếu nói cả ba cặp, dùng 0,14–0,26 vì GMM và Agglomerative đạt 0,142. |
| 6 | Giữ ví dụ Contact ⇒ The Matrix, ghi “6/103 giỏ hợp lệ, cụm có 104 người”. Đổi “mỗi cụm có mẫu riêng” thành “phân cụm giúp một số luật vượt ngưỡng support”. Sau lọc tối thiểu 20 giỏ, chỉ 12/2.377 cặp (cụm, luật riêng) có ΔLift ≥ 0,30. Nếu thiếu chỗ, nói số RAM khi được hỏi. |
| 7 | Ưu tiên giải thích NDCG@10 bằng lời “đưa phim người dùng thích lên đầu được nhiều điểm hơn”. Tách 6.017 người chấm xếp hạng khỏi 200.648 lượt chấm sai số. Ba seed mô hình dùng chung một lần chia dữ liệu. |
| 8 | Làm nổi hai cột 0,2161 và 0,1784. Viết “tăng 0,0377 điểm, tương đương 21,1%”. Kèm cái giá phải trả là độ phủ 4,5% so với 86,9% của Item-CF. “Kém chính xác nhất” nên đổi thành “NDCG@10 thấp nhất” để tránh lẫn với RMSE. |
| 9 | Bảng và chú thích lặp hướng giả thuyết, phần chữ đầu chú thích vẫn sát đường kẻ. Kết thúc đoạn bảng bằng `\par` trước `\vspace`. Chỉ giữ “Δ = mô hình − đối chứng. H5 dùng 5 phim mồi.” Đổi H2 thành “chưa thấy cải thiện” và H1 thành “giảm trung bình” để dẫn sang trang 10. |
| 10 | Chỉ vào hai nhóm đối lập. Horror có 103 người đánh giá, MF riêng đạt 0,134 so với 0,031. Nhóm đa thể loại có 2.478 người theo nhãn đồng thuận, ClusterPop chênh −0,0015 với MostPop, p sau Holm ≈ 0,925. Đổi câu cuối thành “Với ClusterPop, cụm thể loại tốt hơn cụm ẩn”. MF riêng cho kết quả theo chiều ngược lại ở phụ lục B. |
| 11 | Hai đường cá nhân và pha trộn gần trùng nhau ở hình trái. Dùng nét đứt và ký hiệu khác nhau. Ghi dưới hai hình “858 người, 3/5/10 phim mồi” và “2.284 người, 156 phim năm 2000”. Hệ số 2,4 so với hồ sơ toàn cục. Hồ sơ cá nhân vẫn dẫn đầu ở H4. |
| 12 | Dùng hai cấu hình ở mục 2. Nếu giữ công thức, giải thích ngắn λ càng cao càng ưu tiên thứ tự gốc. |
| 13 | Bảng độ trễ dùng nhãn p95 trong khi QA ghi “p95 / max”, mỗi ca chỉ 5 hoặc 10 lượt. Trên slide chỉ cần trung vị của ba thao tác. Chuyển số test, chi tiết máy và số lượt đo sang ghi chú. O(1) chỉ mô tả thao tác tra cứu trong chỉ mục. |
| 14 | Ảnh hiện chỉ có khối MovieLens. Phóng to lý do của Terminator 2, tô đậm “luật toàn cục, Lift 1,92”. Chuẩn bị thêm ảnh TMDB trong ghi chú để dùng khi demo bị gián đoạn. |
| 15 | Thay “đừng tách cứng mô hình” bằng “MF riêng giảm điểm trung bình, riêng Horror tăng rõ”. Ưu tiên hai hướng có thể đo được là so sánh cùng tập ứng viên và lấy phản hồi người dùng thật cho TMDB. |
| 16 | Giữ QR và URL dạng chữ. Trước khi chuyển sang hỏi đáp, nhắc lại kết quả ClusterPop và giới hạn độ phủ. |

### Bốn trang phụ lục

- **A · Bảng tám mô hình.** Giữ làm tài liệu tra cứu. Khoanh hai hàng MostPop và ClusterPop. Ghi độ lệch chuẩn của Coverage theo điểm phần trăm. Tách chú thích khỏi đường kẻ cuối như ở trang 9.
- **B · Độ bền.** Báo cáo k = 3 giữ chiều chênh lệch trung bình. [CSV](../results/cluster_sensitivity.csv) chưa kèm p sau Holm cho k = 3. Giữ hai kết quả cụm ẩn, vì chúng giải thích vì sao không thể chọn một cách biểu diễn cho mọi mô hình.
- **C · Giải thích kết quả.** Đổi tiêu đề thành “Các cơ chế có thể giải thích kết quả”. [Item-CF](../src/itemcf.py#L93) còn yêu cầu độ tương đồng dương và chỉ giữ 20 láng giềng tốt nhất. Hai người chấm chung là điều kiện cần. Đề xuất kiểm tra ảnh hưởng của hệ số co bằng một thí nghiệm riêng.
- **D · Công thức API.** Nếu gọi là “công thức thực tế”, ghi rõ điều kiện có nhân tố ẩn ở MovieLens. Ở TMDB, chuẩn hóa min–max điểm ngữ nghĩa, cộng thưởng luật thể loại tối đa 0,02, chỉ thưởng trạng thái ở chế độ Tất cả và chặn điểm trong [0, 1]. Nếu cần ít chữ hơn, đổi tiêu đề thành “Các thành phần chính của điểm gợi ý”.

## 4. Kịch bản demo 3 phút đã đối chiếu với dữ liệu hiện tại

Đã gọi các hàm xử lý API với mô hình sẵn có và kiểm tra tên nút trong mã giao diện. Đây là kịch bản đề xuất, chưa bấm giờ trên máy chiếu. Ưu tiên thao tác ở tab Gợi ý vì ba tab phân tích đã xuất hiện trên slide.

| Thời gian | Thao tác | Điều cần cho người xem thấy |
|---|---|---|
| 0:00–0:20 | Mở tab dữ liệu, sau đó chuyển sang Gợi ý. | Bốn thẻ hiển thị 699.288 lượt train, 6.040 người, 3.883 phim và 97,02% độ thưa train. Hopkins trên web là 0,7477 cho một lần tính. Slide 4 dùng trung bình 5 lần, xấp xỉ 0,750. |
| 0:20–1:00 | Chọn Matrix, The (1999) của MovieLens, ID 2571. Giữ Cân bằng và bộ lọc Tất cả. | Cụm 0, Terminator 2 kèm luật toàn cục Lift 1,92, tiếp theo là Aliens và The Terminator. Chuyển xuống TMDB để chỉ *Ma Trận: Tái Lập*. Bỏ lời hứa về Tenet và Minority Report trong kịch bản cũ. |
| 1:00–1:25 | Chọn riêng Toy Story (1995), ID 1, lọc Sắp chiếu. | Bản dữ liệu hiện tại còn hai kết quả theo quy tắc thể loại. Nói rõ giới hạn về độ tuổi. Chuyển lại Tất cả trước bước kế tiếp. |
| 1:25–2:05 | Chọn Your Name, Get Out, Mai và Mad Max. So sánh **Cân bằng** với **Gốc**. | Với λ = 0,75, lần kiểm tra cho thấy Furiosa, Dáng Hình Thanh Âm, Tội Đồ và Taxi, em tên gì? ở bốn vị trí đầu. Chỉ vào sự thay đổi thứ tự. Tránh hứa mỗi gu luôn có một vị trí. |
| 2:05–2:40 | Chuyển về Cân bằng, chọn Người dùng mẫu 42, đổi Cluster-Aware MF và ClusterPop rồi Xem thêm 10 phim. | Với cả hai mô hình, 10 kết quả đầu giữ nguyên khi mở rộng từ 10 lên 50. Chọn hai tựa đầu làm mốc để người xem theo dõi. |
| 2:40–3:00 | Mở tab so sánh, quay lại slide 15. | “Global MF dự đoán điểm tốt nhất. ClusterPop xếp hạng tốt nhất trong tám mô hình trên bộ dữ liệu này, nhưng chỉ phủ 4,5% danh mục.” |

**Lưu ý cho người demo.** [QA](milestone3_qa_signoff.md) ghi 6/10 phim trúng test cho người dùng 42. Đếm lại trường `in_test_liked` cho ClusterPop với k = 10 được **5/10 khi λ = 0,75** và **4/10 khi λ = 1**. Cả hai lần đều loại 185 phim. Ghi rõ λ khi cập nhật QA và tránh dùng tỷ lệ của một người để thay cho kết quả đánh giá toàn tập.

## 5. Chuẩn bị máy và trả lời phản biện

**Phân bổ 15 phút.** Trang 1–3 dùng 1 phút 30 giây, trang 4–6 dùng 2 phút 30 giây, trang 7–11 dùng 4 phút 30 giây, trang 12–13 dùng 1 phút 30 giây, trang 14 gồm 3 phút demo, trang 15–16 dùng 1 phút. Còn 1 phút chuyển cửa sổ hoặc xử lý sự cố.

- [ ] Bỏ đường dẫn máy cá nhân trong kịch bản. Mở từ thư mục gốc dự án. Chuẩn bị sẵn dữ liệu đã chia, mô hình, thư viện và bản build UI mới nhất. [run_all.ps1](../run_all.ps1) ưu tiên bản build có sẵn nếu thấy `.next/BUILD_ID`.
- [ ] Kiểm tra `/health` có embedding đã nạp và 1.873 phim. Gọi `/users/42/recommendations?model=cluster_popularity&k=10&mmr_lambda=0.75`, xác nhận `excluded_watched_count = 185`. Chỉ nhìn chấm Online chưa đủ để phát hiện thiếu validation.
- [ ] Thử mất mạng và tải lại trang với bộ nhớ đệm trống. Chuẩn bị ảnh hai khối gợi ý, bảng mô hình và PDF cục bộ. Nếu demo trực tiếp bị gián đoạn, chuyển ngay sang ảnh và nói tiếp từ ví dụ Matrix.
- [ ] Sau khi sửa, xuất PDF, kiểm tra riêng trang 9, 12, 13, 14 và phụ lục A ở kích thước trình chiếu. Bản hiện tại đã biên dịch được 20 trang bằng XeLaTeX hai lượt.

| Câu hỏi dễ gặp | Câu trả lời ngắn |
|---|---|
| Vì sao dùng k = 5 khi k = 3 có Silhouette tốt hơn? | k = 5 giúp nhận diện nhóm Horror, có Davies–Bouldin thấp nhất trong dải khảo sát. Khi thử k = 3, ClusterPop vẫn vượt MostPop. |
| Có phải 88,6% luật phản ánh sở thích độc quyền? | Đây là tỷ lệ không có trong danh sách toàn cục sau lọc. Luật có thể rớt ngưỡng support toàn cục dù Lift gần nhau. |
| H5 bị bác bỏ, tại sao vẫn dùng cụm cho người mới? | Hồ sơ cá nhân mạnh hơn hồ sơ cụm khi đã có phim mồi. Ứng dụng phối hợp nhiều tín hiệu. Muốn biết riêng phần đóng góp của cụm, cần chạy cùng công thức khi bật và tắt thành phần này. |
| MF riêng kém vì thiếu dữ liệu hay vì ít phim ứng viên hơn? | Cả hai cùng thay đổi. Đối chứng seed 0 trong review báo cáo cho thấy giới hạn danh mục của Global MF vẫn chưa tái tạo được mức tăng ở Horror. Cần kiểm tra cả ba seed. |
| Điểm 0,2161 có phải chất lượng của web sau MMR? | Đó là trung bình ba seed của ClusterPop trước MMR. Kết quả sau xếp lại phụ thuộc λ, số ứng viên và mô hình đang phục vụ. |
