# Review báo cáo MovieSeg và đề xuất cải thiện mã nguồn

Rà soát ngày 20/12/2026 trên `main`, commit `e06816d`. Số trang dưới đây theo số in trong [báo cáo PDF](report/report.pdf), tương ứng với [nguồn LaTeX](report/report.tex). Phần trình bày và kịch bản thực hành có [bản review riêng](review_slides.md).

## 1. Kết luận sau khi đối chiếu

**Có thể giữ kết luận chính của H1–H5. Cần sửa phần suy rộng từ thí nghiệm sang ứng dụng trước khi nộp.** Đặc biệt, kết quả MMR trong Hình VI.6 tái lập được, nhưng cấu hình đang phục vụ người dùng cho kết quả khác. Hai điểm còn lại cần xử lý sớm là phạm vi của Kids Guard và khả năng loại phim đã xem trên máy mới.

Bản hiện tại đã phân biệt `n_init=10` với phép thử 50 lần khởi tạo, sửa công thức Item-CF, bổ sung độ lệch chuẩn, khoảng tin cậy, hiệu chỉnh Holm và giải thích ví dụ Matrix. Nên giữ các thay đổi này. Từ 144.960 dòng trong [per_user_metrics.parquet](../models/artifacts/per_user_metrics.parquet), tính trung bình NDCG@10 theo từng seed rồi lấy trung bình và độ lệch chuẩn mẫu của ba seed cho kết quả khớp [metrics.json](../models/artifacts/metrics.json) ở cả tám mô hình.

| Ưu tiên | Vị trí | Việc cần làm |
|---|---|---|
| P0 | VI.9, VIII.2, slide 12 | Tách kết quả MMR với 40 và 150 ứng viên. Ghi rõ cấu hình nào được dùng khi demo. |
| P0 | VII.1–VII.2, README, demo | Phát hiện thiếu dữ liệu validation và thu hẹp cam kết về lọc độ tuổi. |
| P1 | III.1, III.4, VI.2–VI.8 | Ghi đúng tập ứng viên, mẫu đánh giá và giới hạn suy luận của từng thí nghiệm. |
| P1 | IV–V, VII.2 | Bổ sung kiểm tra độ ổn định, số giỏ giao dịch, công thức thực tế và điều kiện áp dụng. |
| P2 | VII.3–VII.4, quy trình tái lập | Chọn ảnh có thể đọc được, ghi điều kiện đo độ trễ, kiểm soát phiên bản môi trường. |

## 2. P0 — Ba vấn đề ảnh hưởng trực tiếp đến demo

### 2.1. MMR thay đổi đáng kể khi tăng số ứng viên

**Trang 24–25 và 32.** [eval_mmr.py](../src/eval_mmr.py#L140) gọi `candidate_pool_size(10)` và lấy 40 phim. [API](../api/main.py#L1367) dùng tối thiểu 150 phim để giữ thứ tự khi tải thêm đến 50. [rerank.py](../src/rerank.py#L318) dùng độ liên quan theo hạng `1 − rank/M` khi mô hình chỉ cung cấp danh sách như ClusterPop. Tăng M từ 40 lên 150 làm chênh lệch điểm giữa hai hạng liên tiếp nhỏ đi, nên cùng λ có thể tạo thứ tự rất khác.

Đối chiếu trên **cùng 6.017 người, seed mô hình 0, ClusterPop, top-10, loại train + validation**. ILD là trung bình khoảng cách Jaccard thể loại giữa 45 cặp phim trong mỗi danh sách.

| Cách chạy | λ | M | NDCG@10 | ILD |
|---|---:|---:|---:|---:|
| Gốc, không xếp lại | 1,00 | 40 | 0,2160 | 0,7110 |
| Chạy lại `src.eval_mmr` | 0,75 | 40 | 0,2164 | 0,7305 |
| Gọi trực tiếp `get_recommendations` theo cấu hình giao diện | 0,75 | 150 | 0,2059 | 0,7835 |

Hai dòng đầu khớp [CSV gốc](../results/mmr_tradeoff.csv). Dòng cuối là phép đo bổ sung trong lần review này. So với danh sách gốc, cấu hình giao diện tăng ILD khoảng 0,073 và giảm NDCG@10 khoảng 4,7% tương đối. Đây là kết quả mô tả trên một seed. Chưa có kiểm định cho mức giảm này.

**Câu thay cho đoạn cuối VI.9**

> Với 40 ứng viên ở seed 0, λ = 0,75 tăng độ đa dạng và giữ NDCG@10 gần mức ban đầu. Giao diện dùng 150 ứng viên để hỗ trợ phân trang. Khi áp dụng cấu hình này cho ClusterPop, độ đa dạng tăng thêm và NDCG@10 giảm còn 0,2059. Cần chọn λ theo mục tiêu của cấu hình triển khai.

**Cách tái hiện.** Chạy từ thư mục gốc với dữ liệu đã chia sẵn. Lệnh đầu ghi vào thư mục tạm trên Linux. Đoạn sau gọi hàm xử lý API với nhãn test chỉ dùng để chấm kết quả.

```bash
python -m src.eval_mmr --lambdas 1 0.75 --out /tmp/movieseg-mmr-review.csv
```

```python
from itertools import combinations
import numpy as np
import pandas as pd
from api.main import artifacts, get_recommendations

test = pd.read_parquet("data/processed/test.parquet")
truth = test[test.rating >= 4].groupby("user_id").movie_id.agg(set)
genres = {i: set(m["genres"].split("|")) for i, m in artifacts["movies_dict"].items()}
discount = 1 / np.log2(np.arange(2, 12))
scores = []
for user, liked in truth.items():
    out = get_recommendations(int(user), k=10, model="cluster_popularity", mmr_lambda=0.75)
    ids = [m["movie_id"] for m in out["recommendations"]]
    ndcg = discount @ [int(i in liked) for i in ids] / discount[:len(liked)].sum()
    ild = np.mean([1 - len(a & b) / len(a | b)
                   for a, b in combinations([genres[i] for i in ids], 2)])
    scores.append((ndcg, ild))
print(len(scores), np.mean(scores, axis=0))
```

**Đề xuất code.** Dùng chung hàm chọn số ứng viên và cách tính độ liên quan cho đánh giá và phục vụ. Giữ M cố định cho các trang 10–50. Xuất thêm M, cách tính điểm và giới hạn series vào CSV. Chọn λ trên validation trước khi báo cáo test. Tách thử nghiệm bật/tắt giới hạn series tại cùng λ vì hiện hai yếu tố thay đổi cùng lúc ở ngưỡng 0,75.

**Kiểm tra sau sửa.** Với cùng mô hình, seed, M, λ và danh sách loại trừ, so sánh chính xác 10 ID theo thứ tự giữa hai đường chạy. Kiểm tra thêm 10 ID đầu của k = 50. Làm riêng cho ClusterPop và Global MF vì hai mô hình dùng điểm liên quan khác nhau.

### 2.2. Bản clone mới có thể gợi ý lại phim đã chấm dù báo Online

[.gitignore](../.gitignore) bỏ qua `data/*`. [Hướng dẫn chạy nhanh](../README.md) chỉ yêu cầu các mô hình đã lưu. Khi thiếu hoặc không đọc được `val.parquet`, [load_artifacts](../api/main.py#L249) dùng từ điển rỗng. [Health check](../api/main.py#L1438) vẫn trả `healthy` và [giao diện](../ui/src/app/page.tsx#L435) hiện Online. Lịch sử train còn phụ thuộc vào `itemcf_model.user_ratings` ngay cả khi chọn mô hình khác.

Thử bỏ riêng lịch sử validation của người dùng 42 trong bộ nhớ, giữ ClusterPop, k = 10, λ = 0,75. Số phim loại trừ giảm từ **185 xuống 162**. Bảy phim trong top-10 đã có trong validation, gồm các ID `1196, 1214, 1580, 2916, 1270, 1198, 593`. Khôi phục lịch sử thì không còn phim trùng. Thiếu `test.parquet` ảnh hưởng cờ đối chiếu `in_test_liked`, cần tách khỏi điều kiện tạo gợi ý.

- **Sửa ngay trong tài liệu** bằng cách hướng dẫn chạy `python -m src.download_data --dataset ml-1m` rồi `python -m src.split` khi chuẩn bị máy mới. Làm trước buổi trình bày, khi còn mạng.
- **Sửa trong code** bằng cách xuất tập ID đã chấm theo người dùng cùng phiên bản mô hình hoặc kiểm tra rõ dữ liệu cần thiết lúc khởi động. Báo trạng thái thiếu dữ liệu theo chức năng. Có thể tiếp tục cho phép gợi ý người dùng mới.
- **Test hồi quy** nên dùng tập validation cố định, khác rỗng. [Test hiện tại](../tests/test_semantic_api.py#L718) đọc tập đối chiếu từ chính dữ liệu đã nạp nên giao với tập rỗng luôn rỗng. Thêm ca thiếu tệp, tệp lỗi và thiếu Item-CF.

### 2.3. Kids Guard chỉ có căn cứ từ nhãn thể loại

**Trang 28, slide 13–14 và kịch bản demo.** [Bộ lọc](../api/main.py#L708) dùng các nhãn như Children's, Family, Horror và Thriller. [Danh mục TMDB](../models/artifacts/vn_movies.json) không có trường phân loại độ tuổi. Khi không có kết quả qua bộ lọc chặt, [nhánh TMDB](../api/main.py#L2785) có thể nới điều kiện. Với Toy Story và bộ lọc Sắp chiếu, hai kết quả là *Phim Angry Birds 3* và *Người Mẹ Xấu*. Phim thứ hai có nhãn Action và Family. Hai nhãn này không xác định độ tuổi phù hợp.

> Khi tất cả phim mồi có dấu hiệu phù hợp với thiếu nhi, hệ thống ưu tiên phim gia đình và loại một số thể loại theo quy tắc. Dữ liệu hiện tại chưa xác minh phân loại độ tuổi.

Nếu cần chế độ lọc tuổi nghiêm ngặt, bổ sung nguồn phân loại theo thị trường, hiển thị trạng thái chưa xác minh và kiểm thử khi thiếu chứng nhận, khi không có ứng viên đạt yêu cầu và khi người dùng chọn nhiều gu. Trong phạm vi đồ án hiện tại, ưu tiên sửa mô tả và nhãn giao diện.

## 3. P1 — Làm rõ bằng chứng cho từng câu hỏi nghiên cứu

### RQ1 · Mức ổn định phụ thuộc kiểu thử nghiệm

- **Trang 12–13.** [Kết quả NB02](../models/artifacts/rq1_clustering.json) ghi nhận cụm Horror xuất hiện 10/10 lần trên toàn bộ dữ liệu khi `n_init=50`, nhưng chỉ 6/10 lần khi lấy mẫu con 80%. Thay câu khẳng định đã loại trừ cực trị địa phương bằng nhận xét rằng việc tăng số lần khởi tạo cải thiện độ lặp lại trên cùng dữ liệu. Giữ cảnh báo về độ nhạy với mẫu.
- **Đối chứng Hopkins.** [make_shuffled_control](../src/clustering.py#L49) xáo từng cột rồi chuẩn hóa L1 lại theo hàng. Phân phối biên được giữ ở bước xáo, có thể thay đổi sau chuẩn hóa. Nên mô tả đủ hai bước. Tương quan Spearman 0,943 trên các cặp khoảng cách cũng chưa chứng minh thứ tự láng giềng giống nhau. Nếu muốn giữ kết luận về láng giềng, đo tỷ lệ trùng top-10 theo hai khoảng cách.
- **Hình IV.2.** Mẫu PCA lấy tối đa 160 người mỗi cụm, gồm đủ 104 người cụm Horror. Nên thêm câu “Mật độ điểm trên hình không phản ánh tỷ trọng dân số” ngay dưới hình.

### RQ2 · Phân biệt luật vượt ngưỡng và luật mạnh hơn toàn cục

**Trang 15–16.** [create_user_baskets](../src/rules.py#L14) chỉ giữ người có ít nhất hai phim thích. Đếm lại trên train có 6.035 giỏ hợp lệ, lần lượt **1.371, 103, 2.486, 728, 1.347** theo cụm 0–4. Với Horror, mẫu số support là 103 giỏ dù cụm có 104 người. Luật Contact ⇒ The Matrix dựa trên 6 giỏ.

[NB03](../notebooks/03_association_rules.ipynb) đã có phân tích đáng đưa vào báo cáo. Kiểm đếm lại bằng giao các tập người thích từng phim cho thấy **2.993/3.379** là tỷ lệ luật có hướng phân biệt không xuất hiện trong danh sách toàn cục sau lọc. Khi yêu cầu ít nhất 20 giỏ đồng thời thỏa luật, còn **2.377 cặp (cụm, luật)** thuộc nhóm riêng cụm. Trong số này chỉ **12** có Lift cao hơn toàn cục ít nhất 0,30, phân bố 0/0/8/3/1. Đây là ngưỡng mô tả do nhóm chọn.

**Đề xuất code.** Lưu `n_baskets` và `support_count` cùng từng luật. NB03 hiện nhân support với toàn bộ quy mô cụm. Dùng đúng mẫu số giao dịch, kiểm tra tổng bằng 6.035 và hiển thị “6/103 giỏ” cạnh Lift. Ghi thêm ngưỡng tỷ trọng 5% dùng để đưa một thể loại vào giỏ, khác với support 5% giữa các giỏ.

Ở [GET /rules](../api/main.py#L2981), `total` đang bằng số dòng sau `head(limit)`. Để người xem đối chiếu được với Bảng V.2, trả tổng số luật khớp bộ lọc trước khi cắt và hiển thị “20/466 luật” ở [tab Luật kết hợp](../ui/src/app/page.tsx#L1804). Test với `min_support=0.05`, `min_lift=1.5`, giới hạn 5 rồi 20. Tổng toàn cục phải giữ ở 466, chỉ độ dài danh sách thay đổi.

### RQ3 · Xác định mẫu và đối chứng trước khi giải thích kết quả

| Phần | Điều cần ghi rõ |
|---|---|
| VI.2–VI.3 | [evaluate](../src/recsys.py#L156) tính RMSE/MAE trên 200.648 lượt test của 6.040 người. Chỉ số xếp hạng dùng 6.017 người có phim thích. Coverage lấy mẫu số 3.706 phim xuất hiện trong ba tập. Danh mục metadata có 3.883 phim, train có 3.671 phim. |
| VI.4, H2 | Với p sau Holm = 0,929, viết “chưa có bằng chứng ClusterBias cải thiện NDCG@10”. Muốn kết luận tương đương phải xác định biên tương đương. |
| VI.4, H3 | [significance.json](../models/artifacts/significance.json) cho thấy 43,7% người dùng tăng điểm, 33,6% hòa và 22,6% giảm. Mức tăng 21,1% là mức tăng tương đối của trung bình. |
| VI.5.1 | [rq3_tables.py](../src/rq3_tables.py#L117) lập biểu đồ theo nhãn từng seed đã căn chỉnh, còn bảng kiểm định dùng nhãn đồng thuận. Ghi rõ cách gán nhãn để giải thích chênh lệch nhỏ giữa biểu đồ và bảng hiệu. |
| VI.5.2 | [Ba nhóm hoạt động](../results/by_activity.csv) có 2.055, 1.954 và 2.008 người được đánh giá. Thay “bằng nhau” bằng “chia theo phân vị”. Bỏ câu “mọi mô hình đều tốt hơn” vì NDCG@10 Item-CF lần lượt là 0,0356, 0,0319 và 0,0350. |
| VI.8 | [Bảng độ nhạy](../results/cluster_sensitivity.csv) cho thấy chiều chênh lệch H1–H3 giữ nguyên ở k = 3. Bảng không chứa kiểm định ghép cặp cho k = 3. Giới hạn kết luận ở xu hướng trung bình. |

**Đối chứng bổ sung cho H1.** Trong [ClusterAwareMF](../src/mf.py#L601), dự đoán điểm có thể dùng Global MF khi thiếu phim, còn `recommend` xếp hạng trên danh mục của mô hình con nếu có người dùng. Vì vậy H1 đồng thời thay đổi dữ liệu học và tập phim có thể được đề xuất.

Kiểm tra thăm dò với seed 0 bằng cách giữ nguyên điểm Global MF, lọc phim theo `item_to_idx` của mô hình con trước khi chọn top-10, vẫn loại train + validation và giữ nguyên nhãn test.

| Tập người dùng | Global MF đầy đủ | Global MF giới hạn theo cụm | MF riêng cụm |
|---|---:|---:|---:|
| Toàn bộ 6.017 người | 0,09146 | 0,09190 | 0,08992 |
| Horror, 103 người | 0,03501 | 0,03837 | 0,11999 |

Riêng Horror, mô hình con biết 1.463 phim và bỏ ngoài tập ứng viên 65/1.121 lượt thích test. Thu hẹp danh mục chỉ giải thích một phần nhỏ chênh lệch quan sát ở seed này. Nên lặp lại cả ba seed, lưu kết quả từng người và kiểm định ghép cặp trước khi kết luận về nguyên nhân. Giữ riêng các số thăm dò với kết quả ba seed trong báo cáo.

### H4 và H5 · Hai thí nghiệm có cách dựng nhãn khác nhau

- **H4, trang 23–24.** [new_movies.py](../src/new_movies.py) bỏ đánh giá của 156 phim năm 2000 khỏi train khi học hồ sơ. Khi chấm test vẫn loại phim từng được người đó chấm trong train hoặc validation. Trong 2.284 người có phim mới liên quan, hồ sơ cá nhân đạt 0,0917, cụm 0,0747 và toàn cục 0,0310. Hệ số 2,4 lấy mốc toàn cục. [Bảng hiệu](../results/new_movies_diff.csv) cho thấy 83,9% người hòa điểm giữa cụm và toàn cục. Nên nêu tỷ lệ này cạnh mức tăng và giữ giới hạn mô phỏng trên MovieLens.
- **H5, trang 22–23.** [cold_start.py](../src/cold_start.py#L8) yêu cầu ít nhất 10 phim thích trong train và một trong test. Tách 1.715/5.718 người đủ điều kiện khỏi huấn luyện, dùng 857 người chọn tham số và 858 người báo cáo. Phim mồi được lấy ngẫu nhiên từ các phim thích trong train. Nhãn đúng gồm mọi phim thích ở cả ba tập trừ phim mồi. Chỉ loại phim mồi khi xếp hạng. Ghi ngoại lệ này ở Bảng III.3. Không so trực tiếp 0,4592 của H5 với 0,2161 ở bài toán chính.
- **Kiểm định, trang 8 và 20.** Mô tả Wilcoxon theo hạng có dấu của hiệu ghép cặp, hai phía, xử lý số 0 theo Pratt. Khi diễn giải như kiểm định vị trí cần lưu ý tính đối xứng của phân phối hiệu. Bootstrap cho khoảng tin cậy của **hiệu trung bình**. H1–H3 hiệu chỉnh Holm theo từng mô hình tham chiếu, H4 trên cả bảng 4 cặp × 2 chỉ số, H5 theo từng cặp qua 3 giá trị n × 2 chỉ số. Sửa chú thích Bảng VI.3 để phân biệt ba họ kiểm định.

## 4. P1–P2 — Đồng bộ mã nguồn, hình minh họa và khả năng tái lập

1. **Đặt tên đúng cho gợi ý người mới.** [Giao diện](../ui/src/app/page.tsx#L2155) gọi chế độ `cluster` là Cluster-Aware MF. [Backend](../api/main.py#L2075) thực hiện chấm điểm lai và có nhánh khi thiếu nhân tố ẩn. Nên ghi “Kết hợp theo cụm” trong chế độ người mới, giữ tên mô hình gốc cho người dùng mẫu. Trong VII.2.1, ghi công thức 0,38/0,27/0,18/0,17 chỉ áp dụng khi có tín hiệu ẩn. Khi thiếu, trọng số thể loại/chất lượng/phổ biến là 0,56/0,24/0,20.
2. **Sửa công thức TMDB ở VII.2.2.** [API](../api/main.py#L2628) chuẩn hóa min–max điểm ngữ nghĩa trên các ứng viên ngoài phim yêu thích trước khi lọc danh mục. Công thức cần thêm điểm luật thể loại tối đa 0,02 và giới hạn tổng trong [0, 1]. Điểm thưởng trạng thái chỉ bật khi chọn Tất cả. [Phần thưởng cho nhóm phim mồi](../src/rerank.py#L348) chỉ tăng cơ hội xuất hiện trong nhánh TMDB đủ điều kiện, không bảo đảm mỗi gu có một suất. Di chuyển mô tả này từ VII.2.1 sang VII.2.2.
3. **Ảnh và độ trễ.** Trang 29–30 có bốn ảnh toàn màn hình. Thay một ảnh bảng mô hình đã có ở VI.3 bằng ảnh cận cảnh hai kết quả MovieLens và TMDB. Bảng VII.2 đang gộp p95 và max. Giữ nguyên ghi chú 5/10 lượt, ghi thiết bị, trạng thái bộ nhớ đệm, cách tính phân vị và phạm vi đo. Không suy ra thời gian toàn bộ yêu cầu là O(1) từ thao tác tra cứu chỉ mục.
4. **Tái lập.** Máy review phát cảnh báo khi nạp K-Means được lưu bằng scikit-learn 1.8.0 trên 1.9.1. Lưu phiên bản đã dùng để tạo mô hình, kiểm tra tải và dự đoán mẫu trong môi trường sạch. Bổ sung vào README thứ tự tạo `rq1_clustering.json` từ NB02, chạy `src.latent_clusters`, `src.cluster_sensitivity`, `src.eval_mmr` và sinh hình. [make_figures.py](report/make_figures.py#L116) còn đọc train để tính phương sai PCA. Lấy số điểm PCA từ dữ liệu thay cho hằng số 744.

## 5. Phạm vi kiểm chứng và điều kiện chốt bản nộp

Đã đối chiếu mã nguồn, sáu notebook và đầu ra lưu sẵn, mô hình, bảng kết quả, hai nguồn LaTeX, PDF, README, QA và kịch bản demo. Chạy pytest trên Python 3.12.3 được **198 đạt, 3 bỏ qua do thiếu Numba, 14 cảnh báo**. ESLint, TypeScript `--noEmit` và kiểm tra ánh xạ 1.873 phim đều qua. Biên dịch XeLaTeX hai lượt trong thư mục tạm được 43 trang báo cáo và 20 trang slide. Chưa huấn luyện lại toàn bộ, chạy lại sáu notebook, build production hoặc đo lại độ trễ HTTP.

- [ ] Đối chiếu lại Hình VI.6 và slide 12 sau khi thống nhất cấu hình MMR.
- [ ] Trên máy demo, xác nhận người dùng 42 loại 185 phim và không trùng validation.
- [ ] Đồng bộ phần mô tả Kids Guard, H4/H5 và tên mô hình người mới ở báo cáo, slide và lời nói.
- [ ] Kiểm tra bản PDF cuối sau khi sửa, nhất là bảng VI.2–VI.3 và ảnh giao diện.
