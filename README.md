# Dịch máy Anh–Việt bằng Seq2Seq có Attention và Transformer

Bài tập lớn môn Học sâu (Đề tài 8) — Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội (VNU-UET).

---

## 1. Tổng quan dự án

### 1.1. Bài toán và kiến trúc
Hệ thống nhận đầu vào là **câu tiếng Anh** và trả về **bản dịch tiếng Việt** kèm **ma trận attention nguồn–đích** để phân tích căn chỉnh từ. Nhóm tự cài đặt và so sánh hai mô hình huấn luyện từ đầu trên cùng tập dữ liệu, cùng từ điển mức từ và quy mô 37–38 triệu tham số, đồng thời fine-tune một mô hình tiền huấn luyện làm mốc tham chiếu:

- **Seq2Seq LSTM + Bahdanau Attention** (`37,94M` tham số): Encoder/Decoder LSTM một chiều (1 tầng, `embedding_dim=256`, `hidden_dim=256`), cơ chế attention cộng (Bahdanau) có che đệm nguồn (`padding mask`) và tính theo khối (*chunked attention*).
- **Transformer Encoder–Decoder 256** (`36,84M` tham số): 4 tầng Encoder / 4 tầng Decoder, `d_model=256`, 8 head (`d_k=32`), FFN `1024`, mã hóa vị trí hình sin, masking + softmax tính ở FP32 để ổn định số học khi dùng AMP.
- **EnViT5-base (mốc tham chiếu)** (`275,10M` tham số): Fine-tune từ bản nền [`VietAI/envit5-base`](https://huggingface.co/VietAI/envit5-base) (phiên bản `566dbc9`, tiền huấn luyện trên CC100, tokenizer BPE gốc; không dùng bản `envit5-translation` đã fine-tune trên MTet).

### 1.2. Phần tự cài đặt và phần dùng thư viện
- **Nhóm tự cài đặt:**
  - Tiền xử lý văn bản song ngữ ([`src/preprocessing/normalize_data.py`](src/preprocessing/normalize_data.py)), ghép dữ liệu và lọc trùng ([`scripts/build_iwslt_phomt.py`](scripts/build_iwslt_phomt.py)).
  - Từ điển và tokenizer mức từ (`WordTokenizer`, `Vocabulary`, `TokenizerStorage`), `DataLoader` và gom batch theo độ dài (`LengthBatchSampler`) trong [`src/data/`](src/data/).
  - Kiến trúc Seq2Seq LSTM + Bahdanau attention ([`src/models/lstm.py`](src/models/lstm.py), [`src/modules/lstm/`](src/modules/lstm/)) cùng vòng giải mã Greedy/Beam Search (dùng các lớp cơ bản `nn.Embedding`, `nn.LSTM`, `nn.Linear` của PyTorch).
  - Kiến trúc Transformer encoder–decoder ([`src/models/transformer.py`](src/models/transformer.py), [`src/modules/transformer/`](src/modules/transformer/)): tự cài `MultiHeadAttention`, `PositionalEncoding`, `Encoder`, `Decoder`, Greedy/Beam Search; có unit test đối chiếu đầu ra và gradient trực tiếp với `nn.MultiheadAttention` trong [`tests/test_transformer.py`](tests/test_transformer.py).
  - Vòng lặp huấn luyện ([`src/training/trainer.py`](src/training/trainer.py)), lưu/khôi phục checkpoint, thước đo corpus BLEU-4 ([`src/evaluation/metrics.py`](src/evaluation/metrics.py)) và trực quan hóa bản đồ attention ([`src/evaluation/visualization.py`](src/evaluation/visualization.py)).
- **Phần dùng thư viện / mô hình tiền huấn luyện:**
  - PyTorch (tensor, autograd, AdamW, AMP), `safetensors`, `matplotlib`/`seaborn`.
  - Hugging Face `transformers` và `tokenizers` để fine-tune `VietAI/envit5-base`.

### 1.3. Thành viên và phân công

| MSSV | Họ và tên | Hạng mục phụ trách | Minh chứng chính |
| --- | --- | --- | --- |
| `24022357` | Phạm Gia Hồ Huy | **LSTM:** tokenizer, từ điển, DataLoader, bucketing, tự cài Seq2Seq LSTM + Bahdanau attention, checkpoint và huấn luyện LSTM | `src/data/`, `src/models/lstm.py`, `src/modules/lstm/`, `scripts/train_lstm.py` |
| `24022472` | Đỗ Thành Trung | **Transformer:** tự cài `MultiHeadAttention`, Encoder/Decoder, `Trainer`, thước đo BLEU-4 và trực quan hóa | `src/models/transformer.py`, `src/modules/transformer/`, `src/training/trainer.py`, `src/evaluation/` |
| `24022493` | Nguyễn Văn Vũ | **Data, EnViT5-base & kiểm thử:** chuẩn hóa song ngữ, ghép IWSLT'15 + PhoMT, lọc trùng, fine-tune EnViT5-base, kiểm thử, demo và báo cáo | `src/preprocessing/normalize_data.py`, `scripts/build_iwslt_phomt.py`, `notebooks/finetune_envit5.ipynb`, `tests/` |

### 1.4. Bộ dữ liệu
Ghép **IWSLT'15** (có sẵn trong `data/raw/IWSLT_2015/`) với tập con **PhoMT** (lấy mẫu với `seed=36`, lọc trùng cả hai vế, loại 151 cặp có vế trống trong train IWSLT'15). Từ điển mức từ được xây chỉ trên tập train (`min_freq=2`), gồm **57.985** token tiếng Anh và **28.498** token tiếng Việt.

| Tập dữ liệu | IWSLT'15 | PhoMT bổ sung | Tổng thực dùng |
| --- | ---: | ---: | ---: |
| Train | 133.317 | 148.900 | **282.066** |
| Dev | 1.553 | 13.447 | **15.000** |
| Test | 1.268 | 8.732 | **10.000** |

### 1.5. Kết quả chính (Seed 36)
Đánh giá bằng corpus BLEU-4 tự cài (thang 0–100, phân biệt hoa/thường, chấm trên token gốc của câu tham chiếu; giới hạn sinh tối đa 128 token mức từ với LSTM/Transformer và 128 token con BPE với EnViT5-base).

| Mô hình | Tham số (M) | Epoch tốt nhất | Dev BLEU (Greedy) | Test BLEU (Greedy) | Test BLEU (Beam 4) | Chênh lệch ($\Delta$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM + Bahdanau | 37,94 | 10 | 21,66 | 21,03 | **22,50** | +1,47 |
| Transformer 256 | 36,84 | 10 | 24,55 | 24,15 | **25,21** | +1,06 |
| EnViT5-base (fine-tune) | 275,10 | 3 | 38,18 | 37,97 | **38,47** | +0,51 |

Log huấn luyện đầy đủ của cả 3 mô hình (loss/BLEU theo epoch, cấu hình siêu tham số và mã băm SHA-256 đối chiếu dữ liệu) được lưu trong thư mục [`logs/`](logs/):
- [`logs/lstm/`](logs/lstm/): `train.log`, `history.jsonl`, `run_config.json`
- [`logs/transformer/`](logs/transformer/): `train.log`, `epochs.csv`, `training_history.json`, `config.json`
- [`logs/envit5/`](logs/envit5/): `train.log`, `history.json`, `results.csv`, `config.json`, `completed.json`

### 1.6. Cấu trúc thư mục

```text
neural-machine-translation-project/
├── configs/                 # Cấu hình siêu tham số (lstm_config.yaml)
├── data/                    # Dữ liệu gốc IWSLT'15; data/processed/ được gitignore
├── logs/                    # Log huấn luyện và lịch sử metrics của 3 mô hình (seed 36)
│   ├── lstm/
│   ├── transformer/
│   └── envit5/
├── notebooks/               # 4 notebook chạy trên Kaggle để huấn luyện và tái tạo kết quả
│   ├── train_lstm.ipynb
│   ├── train_transformer.ipynb
│   ├── finetune_envit5.ipynb
│   └── acl_figures.ipynb
├── scripts/                 # CLI xây dữ liệu, tokenizer, huấn luyện và so sánh mô hình
├── src/                     # Mã nguồn chính (preprocessing, data, models, modules, training, inference, evaluation)
├── tests/                   # 79 unit test kiểm tra dữ liệu, mô hình, attention và BLEU
├── INTERFACES.md            # Quy ước giao diện giữa các module
├── install_cpu.sh           # Cài PyTorch bản CPU
└── requirements.txt         # Danh sách thư viện phụ thuộc
```

---

## 2. Hướng dẫn tái tạo kết quả bằng Kaggle

Kho mã không chứa dữ liệu lớn và trọng số mô hình đã huấn luyện. Toàn bộ quá trình huấn luyện 3 mô hình và xuất lại bảng kết quả, biểu đồ, phân tích lỗi và bản đồ attention được thực hiện qua 4 notebook độc lập trong thư mục [`notebooks/`](notebooks/).

### 2.1. Chuẩn bị Dataset `processed` (chạy cục bộ 1 lần)

1. **Cài môi trường tối giản** (Python 3.11 hoặc 3.12) và kiểm tra unit test:
   ```bash
   git clone https://github.com/DThanhTrung/neural-machine-translation-project.git
   cd neural-machine-translation-project
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m pytest -q tests
   ```
   *(Nếu máy chỉ có CPU, có thể cài PyTorch CPU bằng `bash install_cpu.sh`.)*

2. **Tải PhoMT và xây bộ dữ liệu ghép (`seed=36`):**
   - Tải tập [vinai/PhoMT trên Hugging Face](https://huggingface.co/datasets/vinai/PhoMT) (yêu cầu đăng nhập và đồng ý điều khoản chỉ dùng cho nghiên cứu/giáo dục; **không** công khai lại tệp PhoMT lên GitHub hoặc Kaggle).
   - Giải nén PhoMT cục bộ (chứa `train/`, `dev/`, `test/` với các tệp `*.en.txt`, `*.vi.txt`), sau đó chạy:
     ```bash
     PHOMT_DIR=/duong/dan/toi/PhoMT
     python -m scripts.build_iwslt_phomt --phomt-dir "$PHOMT_DIR"
     python -m src.preprocessing.normalize_data
     ```
   - Kết quả được tạo tại `data/processed/` gồm 6 tệp (`train/`, `dev/`, `test/`).

3. **Tải dữ liệu lên Kaggle làm Dataset riêng tư:**
   - Nén nội dung `data/processed/` thành `processed.zip` (hoặc giữ nguyên thư mục `processed/` chứa `train/`, `dev/`, `test/`).
   - Tạo một **Kaggle Dataset ở chế độ Private** và tải `processed.zip` lên. Tất cả 4 notebook sẽ tự dò `processed/` hoặc giải nén `processed.zip` trong `/kaggle/input`.

### 2.2. Thiết lập chung trên Kaggle Notebook

Trước khi chạy bất kỳ notebook nào trong `notebooks/`, cấu hình trong **Session Options / Settings** của Kaggle:
- **Internet:** `On` (để notebook tự clone nhánh `main` của repo này từ GitHub và tải checkpoint `VietAI/envit5-base` từ Hugging Face).
- **Accelerator:** Chọn GPU theo từng bước bên dưới.
- **Add Input:** Gắn Dataset riêng tư chứa `processed` (và Output của các phiên trước khi resume hoặc tổng hợp).
- Dùng **Save & Run All** để Kaggle lưu lại thư mục Output cho bước kế tiếp.

### 2.3. Quy trình chạy 4 notebook trên Kaggle

| Bước | Notebook | GPU khuyến nghị | Thời gian xấp xỉ | Thư mục Output chính | Resume giữa chừng |
| :---: | --- | --- | --- | --- | --- |
| 1 | [`notebooks/train_lstm.ipynb`](notebooks/train_lstm.ipynb) | 1× T4 | ~1 giờ 27 phút | `/kaggle/working/lstm_output/` | Trỏ `RESUME_CHECKPOINT` tới `last.pt` |
| 2 | [`notebooks/train_transformer.ipynb`](notebooks/train_transformer.ipynb) | T4 x2 | ~3 giờ 06 phút | `/kaggle/working/transformer_256_seed36/` | Trỏ `RESUME_DIR` tới thư mục cũ |
| 3 | [`notebooks/finetune_envit5.ipynb`](notebooks/finetune_envit5.ipynb) | GPU (T4 / A100) | ~3 giờ 25 phút (A100) | `/kaggle/working/envit5_base_seed36/` | Trỏ `RESUME_DIR` tới thư mục cũ |
| 4 | [`notebooks/acl_figures.ipynb`](notebooks/acl_figures.ipynb) | 1× T4 | ~15–25 phút | `/kaggle/working/acl_report_assets/` | — |

#### Bước 1 — Huấn luyện Seq2Seq LSTM + Bahdanau (`train_lstm.ipynb`)
- **Input:** Dataset riêng tư `processed`.
- **Thiết lập:** GPU **T4** (`MULTI_GPU = False`), 10 epoch, `batch_size=32`, `embedding_dim=256`, `hidden_dim=256`, `seed=36`, chọn checkpoint tốt nhất theo BLEU Greedy trên dev.
- **Output:** `/kaggle/working/lstm_output/` gồm `best.pt`, `last.pt`, `tokenizers/`, `run_config.json`, `history.jsonl`, `train.log`.

#### Bước 2 — Huấn luyện Transformer 256 (`train_transformer.ipynb`)
- **Input:** Dataset riêng tư `processed`.
- **Thiết lập:** GPU **T4 x2**, 10 epoch, 4 tầng encoder/decoder, `d_model=256`, 8 head, FFN `1024`, warmup `4.000` bước (`peak_lr=0.0005`), AMP FP16 + `GradScaler`, `seed=36`.
- **Output:** `/kaggle/working/transformer_256_seed36/` gồm `best.pt`, `last.pt`, `model.safetensors`, `source.json`, `target.json`, `config.json`, `training_history.json`, `epochs.csv`, `train.log`.

#### Bước 3 — Fine-tune EnViT5-base (`finetune_envit5.ipynb`)
- **Input:** Dataset riêng tư `processed`.
- **Thiết lập:** GPU (nếu chạy trên T4 thiếu VRAM, đổi `BATCH = 8`, `ACCUM = 4` ở cell cấu hình để giữ nguyên batch hiệu dụng 32), 3 epoch, `lr=3e-5`, warmup `6%`, `seed=36`. Notebook tự chấm tập test ở cả **Greedy** và **Beam 4**.
- **Output:** `/kaggle/working/envit5_base_seed36/` gồm thư mục `best/` (trọng số tốt nhất), `last.pt`, `config.json`, `history.json`, `results.csv`, `train.log`.

#### Bước 4 — Đánh giá tập test (Beam 4) & Tổng hợp toàn bộ bảng/biểu đồ (`acl_figures.ipynb`)
1. **Chấm test Greedy & Beam 4 cho LSTM và Transformer** (tạo tệp `comparison_seed36/results.csv`, chạy trên Kaggle hoặc máy cục bộ):
   ```bash
   python -m scripts.compare_models \
     --lstm /duong/dan/lstm_output/best.pt \
     --transformer /duong/dan/transformer_256_seed36 \
     --data-dir /duong/dan/processed \
     --output-dir comparison_seed36 \
     --beam
   ```
2. **Chạy [`notebooks/acl_figures.ipynb`](notebooks/acl_figures.ipynb) trên Kaggle (GPU T4):**
   - **Add Input:** Gắn đủ 5 nguồn (notebook tự dò trong `/kaggle/input` và đối chiếu SHA-256 tập test):
     1. Dataset riêng tư `processed`
     2. Output Bước 1 (`lstm_output/`)
     3. Output Bước 2 (`transformer_256_seed36/`)
     4. Output Bước 3 (`envit5_base_seed36/` đầy đủ có thư mục `best/`, hoặc `envit5_finetuned.zip`)
     5. Thư mục chứa `comparison_seed36/results.csv` từ lệnh `compare_models` ở trên
   - **Output:** Đóng gói tại `/kaggle/working/acl_report_assets.zip` gồm:
     - `tables/`: `table_main_results.{csv,tex}`, `table_length_buckets.{csv,tex}`, `all_test_scores.csv`, `oov_and_length_stats.csv`
     - `figures/`: 6 biểu đồ (`fig1_dev_bleu` đến `fig6_oov_and_length_ratio`, định dạng PDF và PNG)
     - `error_analysis/`: `error_examples.csv`
     - `attention/`: bản đồ cross-attention của cả 3 mô hình kèm `attention_translations.csv`
