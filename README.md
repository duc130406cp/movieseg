# movieseg - Phân tích khán giả và gợi ý phim trên MovieLens

Bài tập lớn môn **Khai phá và phân tích dữ liệu**  
Đề tài: **Cluster-Aware Movie Recommendation on MovieLens** (Gợi ý phim theo cụm người xem: kết hợp phân khúc khán giả, luật kết hợp và Matrix Factorization).

Đề tài trả lời câu hỏi:
> **Phân cụm người dùng trước rồi gợi ý trong từng cụm có tốt hơn gợi ý trên toàn bộ dữ liệu không, và nhóm người xem nào được lợi nhất?**

---

## Nội dung thực hiện

- **Khám phá và hiểu dữ liệu (EDA):** Kiểm tra cấu trúc tập dữ liệu MovieLens 1M, đo độ thưa của ma trận tương tác (> 95%), phân tích phân phối điểm và kiểm tra mối liên hệ giữa nhân khẩu học (tuổi, giới tính, nghề nghiệp) với thể loại phim.
- **Phân khúc người xem (RQ1):**
  - Tạo vector sở thích thể loại chỉ từ tập train để tránh rò rỉ dữ liệu sang tập test.
  - Kiểm tra tính khả phân cụm bằng thống kê Hopkins ($H \approx 0.93$).
  - Chọn số cụm $k$ bằng phương pháp Elbow và hệ số Silhouette.
  - Phân tích đặc trưng từng cụm và kiểm định Chi-square với các biến nhân khẩu học.
- **Khai phá luật kết hợp (RQ2):**
  - Chuyển đổi lịch sử đánh giá tích cực ($\ge 4.0$) thành các giỏ giao dịch.
  - Dùng thuật toán FP-Growth khai phá luật toàn cục và luật riêng trong từng cụm.
  - So sánh sự khác nhau giữa luật chung và luật theo cụm, hỗ trợ tra cứu luật theo phim.
- **Mô hình gợi ý phim (RQ3):**
  - Xây dựng mô hình Baseline (kết hợp độ lệch người dùng và độ lệch phim).
  - Cài đặt mô hình Matrix Factorization (tối ưu bằng SGD với hàm mất mát có điều chuẩn $L_2$).
  - Thử nghiệm mô hình gợi ý theo cụm (`ClusterAwareMF`).
  - Đánh giá bằng các độ đo: RMSE, MAE (cho dự đoán điểm) và Precision@10, NDCG@10, Catalog Coverage (cho xếp hạng Top-10).
- **Thử nghiệm nâng cao và người dùng mới (Cold-Start):**
  - Phân cụm người dùng trên không gian vector ẩn $p_u$ từ Matrix Factorization.
  - Mô phỏng kịch bản người dùng mới: suy luận cụm từ vài phim yêu thích ban đầu để đưa ra gợi ý.
- **Triển khai mô phỏng (Local Demo):**
  - Xây dựng API phục vụ mô hình bằng FastAPI (`api/main.py`).
  - Chuẩn bị khung giao diện web bằng Next.js (`ui/`).
  - Viết bộ kiểm thử tự động với pytest (20 test cases).

---
 
## Cấu trúc thư mục

```text
movieseg/
├── api/
│   └── main.py                     # API FastAPI phục vụ gợi ý, phân cụm và luật
├── data/
│   ├── raw/                        # Thư mục chứa dữ liệu thô MovieLens 1M
│   └── processed/                  # Dữ liệu trung gian sau xử lý
├── models/
│   └── v1/                         # File mô hình (.joblib), metadata (.parquet) và metrics.json
├── notebooks/
│   ├── 01_eda.ipynb                # Khám phá dữ liệu và độ thưa ma trận
│   ├── 02_clustering.ipynb         # Phân cụm khán giả và phân tích nhân khẩu học (RQ1)
│   ├── 03_association_rules.ipynb  # Khai phá luật kết hợp toàn cục và theo cụm (RQ2)
│   ├── 04_recommender_models.ipynb # Mô hình Baseline, Matrix Factorization, Cluster MF (RQ3)
│   └── 05_evaluation_and_insights.ipynb # Không gian ẩn, cold-start và tổng kết kết quả
├── references/                     # Bản đề xuất đề tài nội bộ (được gitignore)
│   ├── cluster_aware_movie_recommendation_proposal.md
│   └── project_proposal_movielens.pdf
├── src/                            # Mã nguồn chính của bài tập lớn
│   ├── __init__.py
│   ├── download_data.py            # Tải và giải nén MovieLens 1M
│   ├── preprocessing.py            # Tiền xử lý, chia train/test, tạo ma trận thể loại
│   ├── clustering.py               # Thuật toán phân cụm, Hopkins, Silhouette, Chi-square
│   ├── rules.py                    # Khai phá luật kết hợp FP-Growth
│   ├── recsys.py                   # Mô hình Baseline và các hàm tính độ đo
│   ├── mf.py                       # Matrix Factorization và ClusterAwareMF
│   └── train.py                    # Script huấn luyện offline và lưu artifacts
├── tests/                          # Kiểm thử tự động với pytest
│   ├── test_api.py
│   ├── test_clustering.py
│   ├── test_mf.py
│   ├── test_preprocessing.py
│   └── test_rules.py
├── ui/                             # Giao diện web mô phỏng (Next.js)
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
- **Python 3.11** (khuyến nghị quản lý bằng Miniconda/Conda)
- **Node.js** và **npm**
- **Dataset:** MovieLens 1M (tải tự động bằng script có sẵn)

### 2. Cài đặt môi trường Python
Tạo một môi trường Python 3.11 cho dự án bằng Miniconda/Conda hoặc công cụ quản lý môi trường tương đương. Sau đó mở terminal tại thư mục gốc của dự án và cài các thư viện cần thiết:

```bash
pip install -r requirements.txt
python -m src.download_data --dataset ml-1m
```

Nếu không dùng Conda, có thể dùng công cụ quản lý môi trường Python khác, miễn là môi trường đó dùng Python 3.11 và đã cài đủ file `requirements.txt` của dự án.

## Chạy Notebook/Demo

### Bước 1: Huấn luyện và sinh Model Artifacts
Backend cần mô hình máy học đã được huấn luyện để có thể dự đoán. Mở và chạy toàn bộ các cell trong Notebook:

**Thao tác**: Mở các file trong thư mục `notebooks/` (hoặc chạy lệnh `python -m src.train --out models/v1`) bằng VS Code và chọn **Run All** để chạy toàn bộ các cell.

*Quá trình này sẽ phân tích dữ liệu, huấn luyện các mô hình Baseline, Matrix Factorization, Cluster MF và xuất các file cần thiết vào thư mục `models/v1/`.*

### TV4 — Mốc 1: Item-CF và khởi tạo NCF

Dùng split chung `data/processed/{train,val,test}.parquet`. Chỉ chạy
`python -m src.split` nếu chưa có split; giữ nguyên dữ liệu đã chia khi làm thí nghiệm.

Đánh giá riêng Item-CF bằng hàm `evaluate()` chung, thêm `itemcf` vào
`models/v1/metrics.json` và giữ kết quả các mô hình hiện có:

```bash
python -m src.train --itemcf-only --out models/v1
```

Pipeline đầy đủ `python -m src.train --out models/v1` cũng bao gồm Item-CF.
Item-CF fit trên train một lần, đánh giá trên test một lần với `k=10`, loại phim
đã xem trong train và validation. Vì mô hình tất định, cùng kết quả được dùng
cho 3 seed, độ lệch chuẩn bằng 0. Lưu mô hình tại `models/v1/itemcf_model.joblib`
và thời gian fit/đánh giá tại `models/v1/itemcf_timing.json`.

`src/ncf.py` cung cấp Dataset/DataLoader đọc split chung, ánh xạ ID liên tục chỉ
từ train (index 0 dành cho ID chưa biết), embedding 32/64 chiều và MLP 2–3 tầng
với ReLU, Dropout 0.2. Kiểm tra một batch với MSE, Adam và weight decay:

```bash
python -m src.ncf --smoke-test
python -m pytest tests/test_itemcf.py tests/test_train.py tests/test_ncf.py -q
```

NCF mặc định dùng `--device auto`: ưu tiên GPU CUDA, chuyển sang CPU khi CUDA
không khả dụng. Có thể chọn `--device cpu` hoặc `--device cuda:0`;
chọn CUDA tường minh sẽ báo lỗi nếu không khả dụng. Để dùng NVIDIA GPU, cần
driver hoạt động và bản PyTorch hỗ trợ CUDA. Kiểm tra môi trường bằng:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Mốc 1 chỉ khởi tạo và kiểm tra kiến trúc NCF. Huấn luyện đầy đủ, early stopping
trên validation, giao diện gợi ý và checkpoint thuộc mốc 2. MostPop và các cải
tiến B1/B2 thuộc TV1; bảng so sánh và kết luận theo mức hoạt động sẽ chốt khi có
đủ các kết quả đó. Kết quả Item-CF được đọc từ `metrics.json`, không chép số vào
bảng README.

### Bước 2: Chạy Backend
Mở một cửa sổ Terminal mới:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Backend sẽ khởi chạy tại:
- Kiểm tra trạng thái: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- API Documentation (Swagger): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Bước 3: Chạy Frontend (Next.js)
Mở cửa sổ Terminal thứ 2:

```powershell
cd ui
npm install
npm run dev
```

Nếu PowerShell báo `running scripts is disabled ...` khi chạy `npm`, dùng:

```powershell
cd ui
npm.cmd install
npm.cmd run dev
```

Truy cập ứng dụng tại: **[http://localhost:3000](http://localhost:3000)**

---

## Kết quả thí nghiệm và nhận xét

Bảng kết quả đánh giá trên tập test độc lập:

| Độ đo | Baseline | Global MF | Cluster-Aware MF | Nhận xét |
| :--- | :---: | :---: | :---: | :--- |
| **RMSE (dự đoán điểm)** | 1.0152 | 1.0217 | 1.0436 | Sai số dự đoán điểm của các mô hình ở mức tương đương |
| **MAE (dự đoán điểm)** | 0.8238 | 0.8280 | 0.8523 | Không có sự chênh lệch lớn giữa mô hình cụm và toàn cục |
| **Precision@10 (xếp hạng)** | 0.0050 | 0.0035 | 0.0055 | Mô hình theo cụm có độ chính xác top-10 nhỉnh hơn |
| **NDCG@10 (chất lượng thứ hạng)** | 0.0177 | 0.0153 | 0.0195 | Thứ hạng phim phù hợp trong top-10 được cải thiện |
| **Catalog Coverage@10 (độ phủ)** | 0.26% | 0.59% | **2.03%** | Mô hình theo cụm gợi ý được nhiều phim khác nhau hơn |


### Tóm tắt câu trả lời cho đề tài
1. **Gợi ý theo cụm có tốt hơn gợi ý toàn cục không?**  
   Về sai số điểm số (RMSE, MAE), gợi ý theo cụm không thắng mô hình toàn cục. Tuy nhiên, về chất lượng danh sách Top-10 gợi ý, **gợi ý theo cụm giúp tăng độ phủ danh mục và độ đa dạng**, hạn chế việc hệ thống chỉ lặp đi lặp lại các phim bom tấn phổ biến.
2. **Nhóm khán giả nào được lợi nhất?**  
   - Người xem có gu phim riêng (như phim tài liệu, phim nghệ thuật, phim kinh dị) khi gợi ý trong cụm sẽ nhận được các phim đúng sở thích ngách hơn.
   - Người dùng mới (Cold-Start) khi chọn 2-3 phim ban đầu có thể được gán vào cụm tương ứng để nhận danh sách gợi ý phù hợp ngay từ đầu.
