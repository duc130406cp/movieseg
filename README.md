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

```text
CurvComFy/
├── data/                      # Lưu trữ/cache các bộ dữ liệu (Cora, Citeseer, Elliptic, v.v.)
├── src/
│   ├── models.py              # Kiến trúc GNN nền tảng (GCN, GAT) trả về embeddings
│   ├── train.py               # Unified training loop (hỗ trợ warmup, margin loss, logging)
│   ├── evaluate.py            # Đánh giá Accuracy, Macro-F1 (tách riêng Core vs Boundary), PR-AUC
│   ├── rewiring/              # Các phương pháp Graph Rewiring
│   │   ├── comfy.py           # Pipeline ComFy gốc (xóa liên cụm, thêm nội cụm theo cosine sim)
│   │   ├── ricci_margin.py    # [Đề xuất Phần B] Lọc cạnh theo Forman-Ricci & Boundary Margin Loss
│   │   ├── sdrf.py            # [Baseline] Stochastic Discrete Ricci Flow (Topping et al.)
│   │   └── fosr.py            # [Baseline] First-Order Spectral Rewiring (Karhadkar et al.)
│   └── analysis/              # Các công cụ phân tích & chẩn đoán
│       ├── dirichlet_energy.py# [Phần A] Đo Dirichlet Energy toàn cục và phân tầng Core/Boundary
│       ├── boundary_nodes.py  # [Phần A] Thuật toán phân vùng cộng đồng & gán nhãn nút biên
│       └── explain.py         # [Phần A] Wrapper GNNExplainer trích subgraph giải thích quanh nút biên
├── configs/                   # Chứa các file cấu hình thí nghiệm YAML (vd: cora_default.yaml)
├── notebooks/                 # Jupyter Notebooks vẽ đồ thị năng lượng, phân phối curvature, v.v.
├── results/                   # Lưu kết quả thực nghiệm (.csv, biểu đồ .png, checkpoint mô hình)
├── paper/                     # Bản thảo bài báo LaTeX theo template của hội nghị/workshop
├── requirements.txt           # Danh sách các thư viện Python cần cài đặt
├── Plan.docx                  # Kế hoạch chi tiết tổng thể của dự án (file nội bộ, đã ignore trên git)
└── README.md                  # Tài liệu hướng dẫn này
```

---

## 3. Phân công Công việc (Nhóm 5 người)

| Thành viên | Nhiệm vụ chính | Phạm vi code phụ trách |
| :--- | :--- | :--- |
| **Member 1 & 2** | **Tái lập Baseline** | Hoàn thiện `src/rewiring/sdrf.py`, `src/rewiring/fosr.py`; tái lập kết quả GCN, GAT, SDRF, FoSR, ComFy trên Cora, Citeseer, Roman-Empire với sai số +/- 2%. |
| **Member 3** | **Phần A (Chẩn đoán)** | Phát triển và thực nghiệm với `src/analysis/`; đo Dirichlet energy và vẽ biểu đồ GNNExplainer cho nút biên. |
| **Member 4** | **Phần B (Khắc phục)** | Hoàn thiện `src/rewiring/ricci_margin.py`; tinh chỉnh margin loss, thử nghiệm trên Elliptic Bitcoin dataset. |
| **Member 5** | **Điều phối & Viết bài** | Quản lý tiến độ, viết khung bản thảo LaTeX (`paper/`), theo dõi CFP WSDM 2027 Workshop, tổng hợp bảng số liệu. |

---

## 4. Hướng dẫn Cài đặt Môi trường (Environment Setup)

### Bước 1: Khởi tạo và kích hoạt Virtual Environment (Khuyến nghị Python 3.10 hoặc 3.11)
```bash
# Trên Windows PowerShell:
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Trên Linux / macOS / Colab:
python3 -m venv .venv
source .venv/bin/activate
```

### Bước 2: Cài đặt PyTorch với hỗ trợ GPU (NVIDIA CUDA)
Nếu máy bạn có GPU NVIDIA (như RTX 2060, 3060, 4060, T4 Colab), hãy cài bản PyTorch CUDA tương ứng:
```bash
# Cài đặt PyTorch CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Hoặc nếu dùng CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Bước 3: Cài đặt toàn bộ các thư viện còn lại qua `requirements.txt`
```bash
pip install -r requirements.txt
```

> **Ghi chú về `GraphRicciCurvature`:**
> Code trong `src/rewiring/ricci_margin.py` đã được tích hợp sẵn công thức giải tích unweighted Forman-Ricci:
> $$F(u, v) = 4 - d(u) - d(v) + 3 \cdot \Delta(u, v)$$
> nên hệ thống vẫn chạy ổn định ngay cả khi môi trường chưa cài được bản C-extension của `GraphRicciCurvature`.

---

## 5. Hướng dẫn Chạy Thử nghiệm (Quickstart)

Tất cả các thực nghiệm được điều khiển thông qua `src/train.py` hoặc truyền file cấu hình YAML trong thư mục `configs/`.

### 5.1. Chạy nhanh phương pháp đề xuất (CurvComFy) trên tập Cora:
```bash
python -m src.train --config configs/cora_default.yaml
```

### 5.2. Chạy baseline GCN nguyên bản (không rewiring):
```bash
python -m src.train --dataset Cora --method none --model gcn --epochs 150
```

### 5.3. Chạy baseline ComFy gốc (xóa liên cụm Louvain):
```bash
python -m src.train --dataset Cora --method comfy --model gcn --epochs 150
```

### 5.4. Chạy mô hình với GAT:
```bash
python -m src.train --dataset Cora --method curvcomfy --model gat --epochs 150
```

---

## 6. Checklist Hành động Tuần 1

- [x] Tạo cấu trúc thư mục chuẩn và khởi tạo các module: `src/models.py`, `src/train.py`, `src/evaluate.py`, `src/rewiring/`, `src/analysis/`.
- [x] Cài đặt môi trường virtualenv `.venv` và lập danh sách `requirements.txt`.
- [x] Tạo file cấu hình mẫu `configs/cora_default.yaml` và cập nhật tài liệu `README.md`.
- [ ] **Mọi người trong nhóm:** Clone repo, kích hoạt `.venv`, cài dependencies và chạy thử lệnh Quickstart ở mục 5.1 trên máy cá nhân/Colab.
- [ ] **Member 1 & 2 (Baseline):** Đọc kỹ paper ComFy và SDRF, chuẩn bị lấy code chính thức của Topping et al. (`SDRF`) và Karhadkar et al. (`FoSR`).
- [ ] **Member 3 (Phần A):** Chạy thử `src/analysis/dirichlet_energy.py` trên Cora trước và sau khi chạy ComFy, ghi nhận sự khác biệt về Dirichlet Energy của nút biên.
- [ ] **Member 4 (Phần B):** Chạy thử nghiệm phân phối curvature trên Cora và tải dataset Elliptic Bitcoin.
- [ ] **Member 5 (Lead):** Theo dõi trang CFP Workshop WSDM 2027 (wsdm-conference.org/2027) để nắm hạn nộp bài.
