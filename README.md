# CurvComFy: Curvature-Aware Graph Rewiring for Boundary-Node Preservation in Fraud Detection

> **Đồ án môn học:** AIT3003 — Đề tài #3  
> **Mục tiêu:** Hoàn thiện nghiên cứu và nộp bài báo khoa học tại Workshop mid-tier (WSDM 2027 / TheWebConf 2027)  
> **Timeline:** 6–8 tuần | **Quy mô nhóm:** 5 người  

---

## 1. Giới thiệu Đề tài & Ý tưởng Cốt lõi

### 1.1. Bối cảnh & Điểm nghẽn nghiên cứu
* **Bài báo nền tảng:** *ComFy* (ICLR 2025 — Rubio-Madrigal et al., *"GNNs Getting ComFy: Community and Feature Similarity Guided Rewiring"*). ComFy sử dụng thuật toán phát hiện cộng đồng tĩnh (Louvain) kết hợp với độ tương đồng đặc trưng cosine để xóa các cạnh liên cụm và thêm cạnh nội cụm nhằm tối ưu tính đồng nhất (*homophily*) và giảm over-smoothing.
* **Vấn đề phát hiện (Điểm nghẽn):** Khi ComFy xóa các cạnh nối giữa các cộng đồng, nó **vô tình cô lập các "nút biên" (boundary nodes)** — những nút nằm ở giao điểm giữa các cụm và cần thông tin đa cụm để phân loại. Dù accuracy tổng thể có thể tăng nhẹ, độ chính xác và Macro-F1 riêng trên nhóm nút biên bị sụt giảm nghiêm trọng.

### 1.2. Storyline giải pháp: Kết hợp A -> B liền mạch
1. **Phần A (Chẩn đoán - Diagnostic):**
   * Định lượng mức độ tổn thương của nút biên trước và sau rewiring bằng **Dirichlet Energy cục bộ** (theo công thức *Cai & Wang, ICML 2020 Workshop*).
   * Sử dụng **GNNExplainer** (*NeurIPS 2019*) để chứng minh các cạnh liên cụm quan trọng bị ComFy xóa nhầm.
2. **Phần B (Khắc phục - Curvature-Protected Rewiring & Margin Loss):**
   * Tính toán độ cong rời rạc **Forman-Ricci Curvature** cho từng cạnh trên đồ thị. Những cạnh có độ cong Ricci âm lớn đóng vai trò là "cầu nối cấu trúc" (*bottleneck bridges*).
   * **Bảo vệ cạnh cầu nối:** Trong pipeline ComFy, những cạnh cầu nối này được đưa vào danh sách trắng bảo lưu, không bị xóa bất kể độ tương đồng đặc trưng.
   * **Boundary-Aware Margin Loss:** Bổ sung hàm mất mát phạt khoảng cách embedding trên các cạnh cầu nối với cơ chế warmup để giữ vững khả năng phân biệt của nút biên.
   * **Case study thực tế:** Đánh giá trên mạng lưới giao dịch tài chính **Elliptic Bitcoin Dataset** (đồ thị dị đồng - heterophilic, nơi các tài khoản gian lận cố tình liên kết với tài khoản sạch).
3. **Lưu ý then chốt về Novelty so với SDRF (Topping et al., ICLR 2022):**
   * SDRF dùng độ cong Ricci để giải quyết over-squashing tổng quát trên toàn đồ thị.
   * Đóng góp của dự án ta là: Dùng Forman-Ricci như **bộ lọc bảo vệ cạnh** trong pipeline rewiring theo cộng đồng (ComFy) + cơ chế **Boundary Margin Loss** + kiểm chứng trên **bài toán phát hiện gian lận tài chính**.

---

## 2. Cấu trúc Thư mục Dự án

Cấu trúc mã nguồn tuân thủ nguyên tắc chuẩn trong nghiên cứu: các thuật toán cốt lõi và module tái sử dụng được viết trong `src/*.py`, trong khi các thí nghiệm tương tác, phân tích chẩn đoán và vẽ biểu đồ được tổ chức trong `notebooks/*.ipynb`.

```text
CurvComFy/
├── data/                      # Tự động lưu cache dataset khi chạy lệnh tải
│   └── .gitkeep
├── src/                       # Các module logic nghiệp vụ (tái sử dụng xuyên suốt)
│   ├── models.py              # Kiến trúc GNN nền tảng (GCN, GAT) trả về embeddings
│   ├── train.py               # Unified training loop (hỗ trợ warmup, margin loss, logging)
│   ├── evaluate.py            # Đánh giá Accuracy, Macro-F1 (tách riêng Core vs Boundary), PR-AUC
│   ├── download_data.py       # Script tải tự động toàn bộ 5 bộ dataset
│   ├── rewiring/              # Các phương pháp Graph Rewiring
│   │   ├── comfy.py           # Pipeline ComFy gốc (xóa liên cụm, thêm nội cụm theo cosine sim)
│   │   ├── ricci_margin.py    # [Đề xuất Phần B] Lọc cạnh theo Forman-Ricci & Boundary Margin Loss
│   │   ├── sdrf.py            # [Baseline] Stochastic Discrete Ricci Flow (Topping et al.)
│   │   └── fosr.py            # [Baseline] First-Order Spectral Rewiring (Karhadkar et al.)
│   └── analysis/              # Các công cụ phân tích & chẩn đoán
│       ├── dirichlet_energy.py# [Phần A] Đo Dirichlet Energy toàn cục và phân tầng Core/Boundary
│       ├── boundary_nodes.py  # [Phần A] Thuật toán phân vùng cộng đồng & gán nhãn nút biên
│       ├── explain.py         # [Phần A] Wrapper GNNExplainer trích subgraph giải thích quanh nút biên
│       └── run_diagnostic.py  # Script chạy đo lường chẩn đoán tự động nhiều seed
├── notebooks/                 # Jupyter Notebooks tương tác & vẽ biểu đồ thực nghiệm
│   └── diagnostic_boundary_analysis.ipynb # Notebook chạy chẩn đoán, đo curvature & vẽ đồ thị
├── configs/                   # Chứa các file cấu hình thí nghiệm YAML (vd: cora_default.yaml)
├── results/                   # Lưu kết quả thực nghiệm (.csv, biểu đồ .png, checkpoint mô hình)
├── paper/                     # Bản thảo bài báo LaTeX theo template của hội nghị/workshop
├── requirements.txt           # Danh sách các thư viện Python cần cài đặt
├── Plan.docx                  # Kế hoạch chi tiết tổng thể của dự án (file nội bộ, đã ignore trên git)
└── README.md                  # Tài liệu hướng dẫn này
```

---

## 3. Lệnh Tải Toàn Bộ Dataset (1 Dòng duy nhất)

Toàn bộ 5 bộ dữ liệu trong bài báo (kể cả Elliptic Bitcoin) đều được hỗ trợ tải tự động trực tiếp từ kho lưu trữ. Bạn chỉ cần dán lệnh sau vào terminal là toàn bộ dữ liệu sẽ được tải về thư mục `data/`:

```bash
# Tải toàn bộ 5 bộ benchmark dataset (Cora, Citeseer, Roman-Empire, Amazon-Ratings, Elliptic):
python -m src.download_data --dataset all
```

Hoặc tải riêng từng bộ dữ liệu:
```bash
# Tải Cora
python -m src.download_data --dataset cora

# Tải Citeseer
python -m src.download_data --dataset citeseer

# Tải Roman-Empire (Heterophilic)
python -m src.download_data --dataset roman-empire

# Tải Amazon-Ratings (Heterophilic)
python -m src.download_data --dataset amazon-ratings

# Tải Elliptic Bitcoin Dataset (Financial fraud)
python -m src.download_data --dataset elliptic
```

### Thông tin các bộ dữ liệu:
* **Cora & Citeseer:** Mạng lưới trích dẫn đồng nhất (Homophilic).
* **Roman-Empire & Amazon-Ratings:** Benchmark đồ thị dị đồng (Heterophilic) từ bài báo Platonov et al. (ICLR 2023).
* **Elliptic Bitcoin Dataset:** Mạng lưới giao dịch tài chính Bitcoin phát hiện gian lận rửa tiền (Weber et al., 2019). Nguồn công khai: https://data.pyg.org/datasets/elliptic hoặc https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

---

## 4. Hướng dẫn Cài đặt Môi trường (Environment Setup)

### 4.1. Lựa chọn Phần cứng: GPU RTX 2060 cá nhân vs Google Colab
* **Khuyến nghị chính:** **Nên chạy trực tiếp trên GPU NVIDIA GeForce RTX 2060 (6GB VRAM) của bạn.**
  * *Lý do:* Không bị giới hạn thời gian chạy (timeout), không tốn compute units, code và debug trực tiếp không cần đồng bộ qua Google Drive / GitHub, độ trễ 0ms. Dung lượng 6GB VRAM của RTX 2060 hoàn toàn đáp ứng tốt toàn bộ các tập dữ liệu Cora, Citeseer, Roman-Empire và các time-step của Elliptic Bitcoin.
* **Khi nào nên dùng Google Colab?**
  * Chỉ khi bạn cần treo máy chạy lưới tham số lớn (grid search nhiều seed liên tục qua đêm) và muốn giải phóng máy tính cá nhân cho công việc khác.

### 4.2. Các bước cài đặt

#### Bước 1: Khởi tạo và kích hoạt Virtual Environment (Khuyến nghị Python 3.10 hoặc 3.11)
```bash
# Trên Windows PowerShell:
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Trên Linux / macOS / Colab:
python3 -m venv .venv
source .venv/bin/activate
```

#### Bước 2: Cài đặt PyTorch với hỗ trợ GPU (NVIDIA CUDA 12.1)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### Bước 3: Cài đặt toàn bộ các thư viện còn lại qua `requirements.txt`
```bash
pip install -r requirements.txt
```

#### Bước 4: Đăng ký Kernel cho Jupyter Notebook
```bash
python -m ipykernel install --user --name curvcomfy --display-name "Python 3.11 (CurvComFy .venv)"
```

---

## 5. Hướng dẫn Chạy Thử nghiệm (Quickstart)

### 5.1. Phân tích tương tác qua Jupyter Notebook (Khuyến nghị cho nghiên cứu)
Mở file `notebooks/diagnostic_boundary_analysis.ipynb` trong IDE, chọn kernel `Python 3.11 (CurvComFy .venv)`:
* Từng cell sẽ thực hiện: nạp dữ liệu, tách nút biên, tính phân phối độ cong Forman-Ricci, huấn luyện so sánh Raw GCN vs ComFy vs CurvComFy, và vẽ biểu đồ kết quả trực tiếp.

### 5.2. Chạy nhanh qua dòng lệnh (CLI)
* **Chạy phương pháp đề xuất (CurvComFy) theo file cấu hình:**
  ```bash
  python -m src.train --config configs/cora_default.yaml
  ```
* **Chạy thí nghiệm chẩn đoán đa seed (Part A diagnostic batch):**
  ```bash
  python -m src.analysis.run_diagnostic --dataset Cora --epochs 100 --seeds 42 43 44 45 46
  ```
* **Chạy baseline GCN nguyên bản (không rewiring):**
  ```bash
  python -m src.train --dataset Cora --method none --model gcn --epochs 150
  ```
* **Chạy thực nghiệm phát hiện gian lận trên mạng lưới Elliptic Bitcoin:**
  ```bash
  python -m src.train_elliptic --epochs 50
  ```

---

## 6. Tổng hợp Kết quả Thực nghiệm Sơ bộ

### 6.1. Chẩn đoán Tổn thương Nút biên (Cora & Citeseer qua 5 seed)
| Dataset | Phương pháp | Accuracy tổng | Core Macro-F1 | Boundary Macro-F1 |
| :--- | :--- | :---: | :---: | :---: |
| **Cora** | Raw GCN | 80.88 +/- 0.79% | 81.00 +/- 0.50% | **71.44 +/- 2.83%** |
| | ComFy (ICLR 2025) | 78.58 +/- 1.07% | 80.18 +/- 1.16% | **60.08 +/- 3.08%** (sụt giảm -11.36%) |
| | **CurvComFy (Ours)** | **80.20 +/- 0.45%** | **80.81 +/- 0.61%** | **65.24 +/- 3.48%** (hồi phục +5.16%) |
| **Citeseer** | Raw GCN | 68.82 +/- 0.81% | 65.20 +/- 0.88% | **63.38 +/- 7.27%** |
| | ComFy (ICLR 2025) | 69.48 +/- 0.28% | 66.59 +/- 0.94% | **54.51 +/- 2.56%** (sụt giảm -8.87%) |
| | **CurvComFy (Ours)** | 68.04 +/- 1.03% | 65.43 +/- 1.09% | 52.97 +/- 3.45% |

### 6.2. Phát hiện Gian lận Rửa tiền trên Elliptic Bitcoin Dataset
| Phương pháp | Illicit Recall (Bắt trúng gian lận) | Illicit F1-Score | PR-AUC | Accuracy tổng |
| :--- | :---: | :---: | :---: | :---: |
| Raw GCN | 53.74% | 42.17% | 44.04% | 90.43% |
| ComFy (ICLR 2025) | 55.49% | 48.16% | 43.14% | 92.24% |
| **CurvComFy (Ours)** | **67.04%** (+11.55% vs ComFy) | 40.19% | 37.15% | 87.04% |

---

## 7. Bản Thảo Bài Báo (Paper Draft)

Toàn bộ bản thảo bài báo khoa học 4–5 trang (chuẩn format 2 cột) nằm trong thư mục `paper/`:
* `paper/main.tex`: Mã nguồn LaTeX bài báo với đầy đủ các phần: Introduction, Diagnostic Analysis (Part A), CurvComFy Method (Part B với phần phân biệt rõ rệt so với SDRF), Financial Case Study và Conclusion.
* `paper/references.bib`: Danh mục trích dẫn BibTeX đã được xác minh.
* **Biên dịch PDF:** Nén thư mục `paper/` thành file zip hoặc tải 2 file `main.tex` và `references.bib` lên Overleaf để biên dịch ra file PDF hoàn chỉnh.

---

## 8. Phân công Công việc (Kế hoạch Nhóm 5 người)

| Thành viên | Nhiệm vụ chính | Phạm vi code phụ trách |
| :--- | :--- | :--- |
| **Member 1 & 2** | **Tái lập Baseline** | Hoàn thiện `src/rewiring/sdrf.py`, `src/rewiring/fosr.py`; tái lập kết quả GCN, GAT, SDRF, FoSR, ComFy trên Cora, Citeseer, Roman-Empire với sai số +/- 2%. |
| **Member 3** | **Phần A (Chẩn đoán)** | Phát triển và thực nghiệm với `src/analysis/`; đo Dirichlet energy và vẽ biểu đồ GNNExplainer cho nút biên. |
| **Member 4** | **Phần B (Khắc phục)** | Hoàn thiện `src/rewiring/ricci_margin.py`; tinh chỉnh margin loss, thử nghiệm trên Elliptic Bitcoin dataset. |
| **Member 5** | **Điều phối & Viết bài** | Quản lý tiến độ, viết khung bản thảo LaTeX (`paper/`), theo dõi CFP WSDM 2027 Workshop, tổng hợp bảng số liệu. |

---

## 9. Tiến độ Công việc Hiện tại

- [x] Tạo cấu trúc thư mục chuẩn và khởi tạo các module: `src/models.py`, `src/train.py`, `src/evaluate.py`, `src/rewiring/`, `src/analysis/`.
- [x] Cài đặt môi trường virtualenv `.venv` với PyTorch GPU CUDA 12.1 và `requirements.txt`.
- [x] Tạo notebook tương tác `notebooks/diagnostic_boundary_analysis.ipynb` và đăng ký kernel ipykernel.
- [x] Viết script tải tự động toàn bộ 5 bộ dataset qua 1 dòng lệnh (`src/download_data.py`).
- [x] Chạy thí nghiệm chẩn đoán đa seed trên Cora và Citeseer xác nhận hiện tượng tổn thương nút biên.
- [x] Tải dataset Elliptic Bitcoin và chạy thí nghiệm phát hiện gian lận (đạt 67.04% Illicit Recall).
- [x] Soạn thảo toàn văn bản thảo bài báo khoa học trong `paper/main.tex` và `paper/references.bib`.
- [ ] Chạy benchmark mở rộng trên Roman-Empire và Amazon-Ratings.
- [ ] Ghép code thuật toán chi tiết cho 2 baseline SDRF và FoSR.
