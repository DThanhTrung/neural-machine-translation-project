<div align="center">

# Dịch máy Anh–Việt: Seq2Seq Attention & Transformer

*Bài tập lớn môn Học sâu (Đề tài 8) — Trường Đại học Công nghệ, ĐHQGHN (VNU-UET)*

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-T4%20GPU-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-GitHub%20Releases-181717?logo=github)](https://github.com/DThanhTrung/neural-machine-translation-project/releases)
[![Tests](https://img.shields.io/badge/Unit%20Tests-79%20passed-2ea44f)](tests/)

</div>

Repo này chứa toàn bộ mã nguồn, bộ kiểm thử, log huấn luyện và 4 notebook Kaggle cho hệ thống dịch máy Anh–Việt xuất kèm bản đồ attention giữa câu nguồn và bản dịch. Nhóm tự cài đặt và so sánh hai mô hình huấn luyện từ đầu là **Seq2Seq LSTM + Bahdanau Attention** và **Transformer 256** trên cùng bộ dữ liệu và từ điển mức từ, đồng thời fine-tune **EnViT5-base** làm mốc đối chiếu.

### Mục lục
- [1. Tổng quan dự án](#1-tổng-quan-dự-án)
  - [Bài toán và mục tiêu thực nghiệm](#bài-toán-và-mục-tiêu-thực-nghiệm)
  - [Kiến trúc mô hình và phạm vi tự cài đặt](#kiến-trúc-mô-hình-và-phạm-vi-tự-cài-đặt)
  - [Dữ liệu và tiền xử lý](#dữ-liệu-và-tiền-xử-lý)
  - [Kết quả thực nghiệm và log huấn luyện](#kết-quả-thực-nghiệm-và-log-huấn-luyện)
  - [Trọng số đã huấn luyện (GitHub Releases)](#trọng-số-đã-huấn-luyện-github-releases)
  - [Cấu trúc thư mục](#cấu-trúc-thư-mục)
  - [Thành viên và phân công](#thành-viên-và-phân-công)
- [2. Hướng dẫn tái tạo kết quả trên Kaggle](#2-hướng-dẫn-tái-tạo-kết-quả-trên-kaggle)
  - [Chuẩn bị tập `processed` trên máy](#chuẩn-bị-tập-processed-trên-máy)
  - [Thiết lập chung trên Kaggle Notebook](#thiết-lập-chung-trên-kaggle-notebook)
  - [Bước 1: Huấn luyện Seq2Seq LSTM + Bahdanau](#bước-1-huấn-luyện-seq2seq-lstm--bahdanau)
  - [Bước 2: Huấn luyện Transformer 256](#bước-2-huấn-luyện-transformer-256)
  - [Bước 3: Fine-tune EnViT5-base](#bước-3-fine-tune-envit5-base)
  - [Bước 4: Chấm Beam Search và tổng hợp bảng, biểu đồ, attention](#bước-4-chấm-beam-search-và-tổng-hợp-bảng-biểu-đồ-attention)
  - [Một vài lưu ý khi chạy trên Kaggle](#một-vài-lưu-ý-khi-chạy-trên-kaggle)

---

## 1. Tổng quan dự án

### Bài toán và mục tiêu thực nghiệm

Đầu vào của hệ thống là một câu tiếng Anh, đầu ra là câu dịch tiếng Việt kèm ma trận trọng số attention để quan sát cách mô hình căn chỉnh từ khi dịch. Cặp ngôn ngữ Anh–Việt có một số đặc điểm thú vị để kiểm tra chất lượng mô hình: đảo trật tự cụm danh từ (*interesting books* → *sách thú vị*), câu dài nhiều mệnh đề cần giữ ngữ cảnh xa để chọn đúng nghĩa từ đa nghĩa, và mật độ tên riêng/từ hiếm ngoài từ điển (OOV).

Toàn bộ thực nghiệm trong dự án xoay quanh ba câu hỏi chính:
1. Khi dùng chung dữ liệu, chung từ điển mức từ và giữ quy mô khoảng 37–38 triệu tham số, **Seq2Seq LSTM + Bahdanau** và **Transformer 256** chênh lệch nhau bao nhiêu điểm BLEU-4 và hay mắc những kiểu lỗi nào?
2. Trên cùng một checkpoint đã train xong, chuyển từ giải mã **Greedy** sang **Beam Search ($k=4$)** giúp tăng thêm bao nhiêu điểm BLEU-4 ở từng mô hình?
3. Chất lượng dịch biến thiên ra sao theo **độ dài câu nguồn** và tỉ lệ từ lạ, và bản fine-tune **EnViT5-base** dùng tokenizer BPE đạt mốc nào trên cùng tập test?

### Kiến trúc mô hình và phạm vi tự cài đặt

Để so sánh sát nhất giữa hai hướng tiếp cận chính của bài tập lớn, hai mô hình tự cài dùng chung từ điển mức từ và cùng giới hạn ngân sách huấn luyện 10 epoch (`seed=36`), còn EnViT5-base đóng vai trò chuẩn đối chiếu tiền huấn luyện.

| Thông số | Seq2Seq LSTM + Bahdanau | Transformer 256 | EnViT5-base (fine-tune) |
| :--- | :---: | :---: | :---: |
| Số tham số (triệu) | 37,94 | 36,84 | 275,10 |
| Chiều biểu diễn (`d_model`) | 256 | 256 | 768 |
| Số tầng Encoder / Decoder | 1 / 1 | 4 / 4 | 12 / 12 |
| Số head / Chiều FFN | — / — | 8 / 1.024 | 12 / 2.048 |
| Tokenizer | Mức từ (58k / 28,5k) | Mức từ (58k / 28,5k) | Subword BPE (gốc) |
| Batch / Số epoch | $\le 32$ / 10 | $\le 32$ / 10 | $16 \times 2$ / 3 |
| Learning rate đỉnh | `1e-3` (cố định) | `5e-4` (warmup 4.000 bước, inv-sqrt) | `3e-5` (warmup 6%, giảm tuyến tính) |
| Precision / Phần cứng | BF16 (mô phỏng) / 1× T4 | FP16 + `GradScaler` / 2× T4 | BF16 / 1× A100 |
| Thời gian chạy (kèm chấm dev) | ~1 giờ 27 phút | ~3 giờ 06 phút | ~3 giờ 25 phút |

**Những phần nhóm tự viết từ đầu:**
- **Seq2Seq LSTM + Bahdanau Attention** ([`src/models/lstm.py`](src/models/lstm.py), [`src/modules/lstm/`](src/modules/lstm/)): dựa trên các lớp cơ bản của PyTorch (`nn.Embedding`, `nn.LSTM`, `nn.Linear`), nhóm tự viết luồng encoder–decoder dùng `pack_padded_sequence`, mặt nạ che vị trí padding nguồn, cơ chế Bahdanau attention cộng tính theo từng khối (*chunked attention*) để tránh tràn VRAM ở câu dài, cùng hai bộ giải mã Greedy và Beam Search (chuẩn hóa độ dài $\alpha = 0{,}6$, hỗ trợ chặn lặp n-gram).
- **Transformer Encoder–Decoder 256** ([`src/models/transformer.py`](src/models/transformer.py), [`src/modules/transformer/`](src/modules/transformer/)): tự cài hoàn toàn `MultiHeadAttention` (chiếu Q/K/V, tách/ghép head, scaled dot-product, mặt nạ padding và causal), mã hóa vị trí hình sin `PositionalEncoding`, mạng FFN, tầng Encoder/Decoder và giải mã Greedy/Beam Search. Khi bật AMP FP16 trên T4, bước masking và softmax được ép sang `float32` dùng `finfo.min` thay cho $-\infty$ để tránh sinh `NaN`. Khối `MultiHeadAttention` đã có 2 unit test trong [`tests/test_transformer.py`](tests/test_transformer.py) kiểm chứng đầu ra, trọng số attention và toàn bộ gradient khớp với `nn.MultiheadAttention` của PyTorch, đồng thời đảm bảo các hàng bị che hoàn toàn vẫn cho gradient hữu hạn.
- **Tiền xử lý, từ điển và DataLoader** ([`src/preprocessing/`](src/preprocessing/), [`src/data/`](src/data/)): tự viết bộ chuẩn hóa câu Anh–Việt, `Vocabulary`, `WordTokenizer`, `TokenizerStorage`, `ParallelTextReader` và `LengthBatchSampler` (gom các câu gần bằng độ dài trong pool 100× batch để giảm lượng padding thừa).
- **Vòng lặp huấn luyện, checkpoint, đánh giá và trực quan hóa** ([`src/training/`](src/training/), [`src/evaluation/`](src/evaluation/)): tự viết `Trainer` (hỗ trợ multi-GPU, AMP, tự thu nhỏ batch với câu rất dài, lưu/khôi phục checkpoint giữa epoch), thước đo **corpus BLEU-4** (clipped precision, brevity penalty, smoothing $\epsilon = 10^{-10}$, chấm trên token gốc của câu tham chiếu để không bị thổi phồng điểm khi `<unk>` khớp `<unk>`; đã test khớp `sacrebleu` tới 8 chữ số thập phân trong [`tests/test_metrics.py`](tests/test_metrics.py)) và hàm vẽ bản đồ attention.

**Những phần dùng thư viện và mô hình tiền huấn luyện:**
- PyTorch cho phép tính tensor, autograd, AdamW, AMP; `safetensors` để lưu trọng số; `matplotlib`/`seaborn` để vẽ biểu đồ.
- Hugging Face `transformers` và `tokenizers` để fine-tune bản nền [`VietAI/envit5-base`](https://huggingface.co/VietAI/envit5-base) (phiên bản `566dbc9`, tiền huấn luyện đơn ngữ Anh–Việt trên CC100). Nhóm chủ động chọn bản nền thay vì `envit5-translation` để không lẫn dữ liệu dịch máy MTet đã fine-tune sẵn.

### Dữ liệu và tiền xử lý

Nhóm ghép **IWSLT'15** (miền phụ đề TED, có sẵn trong `data/raw/IWSLT_2015/`) với một phần lấy mẫu ngẫu nhiên từ **PhoMT** (đa miền, `seed=36`) bằng [`scripts/build_iwslt_phomt.py`](scripts/build_iwslt_phomt.py). Các cặp lấy từ PhoMT đều được kiểm tra lọc trùng cả hai vế (sau khi chuẩn hóa khoảng trắng và `casefold`) với IWSLT'15 và với chính các cặp đã chọn trước đó. Sau khi loại 151 cặp bị trống một vế trong tập train IWSLT'15, kích thước bộ dữ liệu thực dùng như sau:

| Tập dữ liệu | IWSLT'15 (trước lọc) | PhoMT bổ sung (seed 36) | Tổng thực dùng |
| :--- | ---: | ---: | ---: |
| Train | 133.317 | 148.900 | **282.066** |
| Dev | 1.553 | 13.447 | **15.000** |
| Test | 1.268 | 8.732 | **10.000** |

Ở bước chuẩn hóa ([`src/preprocessing/normalize_data.py`](src/preprocessing/normalize_data.py)), dữ liệu được giải mã HTML entity, đưa về chuẩn Unicode NFC, tách dấu phẩy bằng khoảng trắng, ghép lại các dạng rút gọn tiếng Anh bị tách rời (như `don 't` → `don't`) và tách các từ tiếng Việt bị dính chữ thường–hoa. Bộ từ điển mức từ chỉ được xây từ tập train (`min_freq=2`, giữ phân biệt hoa/thường), gồm **57.985** token tiếng Anh và **28.498** token tiếng Việt, trong đó 5 token đặc biệt (`<pad>`, `<s>`, `</s>`, `<unk>`, `<mask>`) nằm ở cuối bảng mã.

### Kết quả thực nghiệm và log huấn luyện

Cả ba mô hình đều được chọn checkpoint tốt nhất dựa trên **BLEU-4 Greedy trên toàn bộ 15.000 câu dev** (epoch 10 với LSTM và Transformer; epoch 3 với EnViT5-base), sau đó đánh giá một lần trên 10.000 câu test với giới hạn sinh tối đa 128 token (mức từ cho LSTM/Transformer, BPE cho EnViT5).

**Bảng kết quả chính trên tập dev và test (BLEU-4 thang 0–100):**

| Mô hình | Tham số (M) | Epoch | Dev BLEU (Greedy) | Test BLEU (Greedy) | Test BLEU (Beam 4) | $\Delta$ Beam |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM + Bahdanau | 37,94 | 10 | 21,66 | 21,03 | **22,50** | +1,47 |
| Transformer 256 | 36,84 | 10 | 24,55 | 24,15 | **25,21** | +1,06 |
| EnViT5-base (fine-tune) | 275,10 | 3 | 38,18 | 37,97 | **38,47** | +0,51 |

**Phân tích BLEU-4 (Greedy) theo độ dài câu nguồn tiếng Anh:**

| Nhóm độ dài (từ) | Số câu test | OOV nguồn | LSTM | Transformer 256 | EnViT5-base |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1–10 | 4.247 | 1,69% | 19,41 | 21,75 | 29,18 |
| 11–20 | 3.102 | 2,29% | 21,09 | 23,79 | 35,41 |
| 21–35 | 1.958 | 2,94% | 21,78 | 25,21 | 40,38 |
| >35 | 693 | 3,28% | 20,85 | 24,53 | 43,42 |

Một vài nhận xét chính rút ra từ bảng số liệu:
- Transformer 256 vượt LSTM cả ở Greedy (+3,12) lẫn Beam 4 (+2,71) dù ít hơn 1,10 triệu tham số. Khoảng cách giữa hai mô hình giãn đều theo độ dài câu nguồn, từ +2,34 ở nhóm 1–10 từ lên +3,68 ở nhóm >35 từ.
- Beam Search ($k=4$) cải thiện điểm cho cả ba hệ thống, nhưng biên độ tăng giảm dần ở mô hình mạnh hơn (+1,47 ở LSTM, +1,06 ở Transformer và +0,51 ở EnViT5).
- Tách từ mức từ chịu ảnh hưởng khá mạnh từ OOV: ở giải mã Greedy trên tập test, tỉ lệ câu đầu ra chứa ít nhất một `<unk>` lên tới **19,31%** ở LSTM và **17,49%** ở Transformer (tỉ lệ token tương ứng là 2,48% và 1,97%), trong khi EnViT5-base dùng BPE chỉ còn **0,72%** (0,05% token).

**Log huấn luyện của nhóm (Seed 36):** toàn bộ log gốc, cấu hình chạy và lịch sử loss/BLEU theo từng epoch được lưu trong thư mục [`logs/`](logs/):
- [`logs/lstm/`](logs/lstm/): `train.log` (log chi tiết từng 100 batch suốt 10 epoch), `history.jsonl` (train/dev loss, dev BLEU, thời gian mỗi epoch), `run_config.json`.
- [`logs/transformer/`](logs/transformer/): `train.log`, `epochs.csv`, `training_history.json` (kèm learning rate cuối mỗi epoch và metadata kiến trúc), `config.json` (kèm SHA-256 của dữ liệu và mã nguồn).
- [`logs/envit5/`](logs/envit5/): `train.log`, `history.json`, `results.csv` (điểm test Greedy và Beam 4), `config.json`, `completed.json`.

### Trọng số đã huấn luyện (GitHub Releases)

Vì tệp trọng số có dung lượng lớn nên không đưa trực tiếp vào kho mã mà đóng gói sẵn trong một tệp nén duy nhất trên **[GitHub Releases](https://github.com/DThanhTrung/neural-machine-translation-project/releases)** (`nmt_checkpoints_seed36.zip`, ~1,44 GiB).

Tệp nén chỉ giữ lại checkpoint tốt nhất cùng tokenizer và metadata của cả 3 mô hình (lược bỏ các file `last.pt` chứa trạng thái optimizer để giữ gọn dưới giới hạn 2 GB):

```text
nmt_checkpoints_seed36.zip
├── lstm_output/                # best.pt, tokenizers/{source,target}.json, run_config.json, history.jsonl, train.log
├── transformer_256_seed36/     # model.safetensors, {source,target}.json, training_history.json, config.json, epochs.csv, train.log
└── envit5_base_seed36/         # best/{model.safetensors,tokenizer.json,config.json,...}, config.json, history.json, results.csv, train.log
```

Sau khi tải và giải nén `nmt_checkpoints_seed36.zip`, bạn có thể bỏ qua bước huấn luyện lại từ đầu và chạy ngay đánh giá/dịch thử bằng `scripts.compare_models` hoặc gắn thẳng vào [`notebooks/acl_figures.ipynb`](notebooks/acl_figures.ipynb) trên Kaggle để tái tạo bảng kết quả, biểu đồ và bản đồ attention.

### Cấu trúc thư mục

```text
neural-machine-translation-project/
├── configs/
│   └── lstm_config.yaml         # Cấu hình mặc định cho LSTM
├── data/
│   └── raw/IWSLT_2015/          # Dữ liệu gốc IWSLT'15 (data/processed/ được gitignore)
├── logs/                        # Log huấn luyện thực tế của cả 3 mô hình (seed 36)
│   ├── lstm/
│   ├── transformer/
│   └── envit5/
├── notebooks/                   # 4 notebook chạy trên Kaggle
│   ├── train_lstm.ipynb
│   ├── train_transformer.ipynb
│   ├── finetune_envit5.ipynb
│   └── acl_figures.ipynb
├── scripts/                     # Các script CLI chính
│   ├── build_iwslt_phomt.py     # Ghép và lọc trùng IWSLT'15 + tập con PhoMT
│   ├── build_tokenizers.py      # Xây và lưu từ điển Anh–Việt từ tập train
│   ├── train_lstm.py            # Huấn luyện Seq2Seq LSTM + Bahdanau
│   ├── train.py                 # Huấn luyện Transformer 256
│   ├── compare_models.py        # Chấm test Greedy/Beam 4 và vẽ attention LSTM vs Transformer
│   ├── evaluate_phomt_beam_search.py  # Hàm hỗ trợ chấm beam search cho LSTM
│   └── utils.py                 # Hàm evaluate_bleu_score chấm trên token gốc
├── src/
│   ├── preprocessing/           # Chuẩn hóa văn bản Anh–Việt
│   ├── data/                    # Vocabulary, WordTokenizer, Dataset, LengthBatchSampler
│   ├── models/                  # Seq2SeqLSTM và Transformers
│   ├── modules/                 # Các khối con LSTM (Bahdanau) và Transformer (MHA, PE, FFN)
│   ├── training/                # Trainer chung và lưu/khôi phục checkpoint
│   ├── inference/               # Wrapper dịch câu cho LSTM
│   └── evaluation/              # Corpus BLEU-4 và vẽ bản đồ attention
├── tests/                       # 79 unit test cho tiền xử lý, dữ liệu, mô hình, attention và BLEU
├── INTERFACES.md                # Quy ước giao diện giữa các module
├── install_cpu.sh               # Cài PyTorch bản CPU
└── requirements.txt             # Danh sách thư viện phụ thuộc
```

### Thành viên và phân công

| MSSV | Họ và tên | Hạng mục phụ trách | Minh chứng chính | Tỉ lệ |
| :--- | :--- | :--- | :--- | ---: |
| `24022357` | Phạm Gia Hồ Huy | Tokenizer/vocab, DataLoader, bucketing, tự cài Seq2Seq LSTM + Bahdanau attention, checkpoint và pipeline Kaggle LSTM | `src/data/`, `src/models/lstm.py`, `src/modules/lstm/`, `scripts/train_lstm.py` | 33% |
| `24022472` | Đỗ Thành Trung | Tự cài Transformer (`MultiHeadAttention`), Encoder/Decoder, `Trainer`, corpus BLEU-4 và trực quan hóa attention | `src/models/transformer.py`, `src/modules/transformer/`, `src/training/trainer.py`, `src/evaluation/` | 33% |
| `24022493` | Nguyễn Văn Vũ | Chuẩn hóa & ghép IWSLT'15 + PhoMT, lọc trùng, fine-tune EnViT5-base, kiểm thử, demo và viết báo cáo | `src/preprocessing/`, `scripts/build_iwslt_phomt.py`, `notebooks/finetune_envit5.ipynb`, `tests/` | 34% |

---

## 2. Hướng dẫn tái tạo kết quả trên Kaggle

Kho mã không chứa dữ liệu lớn đã xử lý và trọng số checkpoint sau khi train. Toàn bộ quá trình huấn luyện 3 mô hình và tái tạo lại bảng kết quả, biểu đồ, phân tích lỗi và bản đồ attention được thực hiện qua 4 notebook độc lập trong [`notebooks/`](notebooks/).

### Chuẩn bị tập `processed` trên máy

Bước này chỉ cần làm một lần ở máy cá nhân để tạo bộ dữ liệu ghép đúng với `seed=36` rồi đưa lên Kaggle.

1. **Clone repo, cài môi trường (Python 3.11 hoặc 3.12) và chạy kiểm thử:**
   ```bash
   git clone https://github.com/DThanhTrung/neural-machine-translation-project.git
   cd neural-machine-translation-project
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m pytest -q tests
   ```
   Nếu máy không có GPU, cài PyTorch bản CPU bằng `bash install_cpu.sh`. Kết quả chạy test đạt đủ 79 test là môi trường đã ổn.

2. **Tải PhoMT và chạy script ghép + chuẩn hóa dữ liệu:**
   - Truy cập [vinai/PhoMT trên Hugging Face](https://huggingface.co/datasets/vinai/PhoMT), đăng nhập và đồng ý điều khoản chỉ dùng cho nghiên cứu/giáo dục. **Không** công khai lại các file PhoMT lên GitHub hay Kaggle.
   - Giải nén PhoMT cục bộ sao cho bên trong có 3 thư mục `train/`, `dev/`, `test/` chứa các tệp `*.en.txt` và `*.vi.txt`, sau đó chạy:
     ```bash
     PHOMT_DIR=/duong/dan/toi/PhoMT
     python -m scripts.build_iwslt_phomt --phomt-dir "$PHOMT_DIR"
     python -m src.preprocessing.normalize_data
     ```
   - Kiểm tra nhanh số dòng đầu ra trong `data/processed/` (cần khớp `282066` dòng train, `15000` dòng dev và `10000` dòng test ở cả hai ngôn ngữ):
     ```bash
     wc -l data/processed/*/*.txt
     ```

3. **Đưa dữ liệu lên Kaggle làm Dataset Private:**
   - Nén nội dung trong `data/processed/` thành `processed.zip` (sao cho khi giải nén có `train/`, `dev/`, `test/`), hoặc upload nguyên thư mục `processed/`.
   - Vào Kaggle → **Datasets** → **New Dataset**, tải lên và chọn chế độ **Private**. Cả 4 notebook đều tự quét `/kaggle/input` để tìm `processed/` hoặc tự giải nén `processed.zip`.

### Thiết lập chung trên Kaggle Notebook

Trước khi chạy bất kỳ notebook nào dưới đây, kiểm tra 3 mục trong thanh **Settings** bên phải màn hình Kaggle:
- **Internet:** chuyển sang `On` để notebook tự `git clone` nhánh `main` từ GitHub và tải trọng số nền `VietAI/envit5-base` từ Hugging Face.
- **Accelerator:** chọn đúng loại GPU theo từng notebook ở bảng dưới.
- **Add Input:** gắn Dataset Private chứa `processed` (và gắn thêm Output của các notebook trước khi cần resume hoặc chạy bước tổng hợp).
- Khi chạy chính thức nên dùng **Save & Run All** để Kaggle đóng gói lại toàn bộ thư mục `/kaggle/working/` làm Output, giúp gắn trực tiếp sang các bước sau mà không phải tải về máy.

| Bước | Notebook | GPU khuyến nghị | Thời gian xấp xỉ | Thư mục Output | Cách resume khi ngắt phiên |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | [`notebooks/train_lstm.ipynb`](notebooks/train_lstm.ipynb) | T4 (1×) | ~1 giờ 27 phút | `/kaggle/working/lstm_output/` | Trỏ `RESUME_CHECKPOINT` tới `last.pt` |
| 2 | [`notebooks/train_transformer.ipynb`](notebooks/train_transformer.ipynb) | T4 x2 | ~3 giờ 06 phút | `/kaggle/working/transformer_256_seed36/` | Trỏ `RESUME_DIR` tới thư mục Output cũ |
| 3 | [`notebooks/finetune_envit5.ipynb`](notebooks/finetune_envit5.ipynb) | T4 / A100 | ~3 giờ 25 phút (A100) | `/kaggle/working/envit5_base_seed36/` | Trỏ `RESUME_DIR` tới thư mục Output cũ |
| 4 | [`notebooks/acl_figures.ipynb`](notebooks/acl_figures.ipynb) | T4 (1×) | ~15–25 phút | `/kaggle/working/acl_report_assets/` | — |

### Bước 1: Huấn luyện Seq2Seq LSTM + Bahdanau

Mở [`notebooks/train_lstm.ipynb`](notebooks/train_lstm.ipynb) trên Kaggle với **1 GPU T4** (`MULTI_GPU = False`) và gắn Dataset Private `processed`.

- Ở cell đầu, notebook đặt sẵn cấu hình chính thức: `EPOCHS = 10`, `BATCH_SIZE = 32`, `EMBEDDING_DIM = 256`, `HIDDEN_DIM = 256`, `MAX_DECODE_LENGTH = 128`, `SELECT_BY = "dev_bleu"`.
- Notebook tự gọi `scripts.build_tokenizers` để xây từ điển trên tập train (`min_freq=2`), sau đó chạy `scripts.train_lstm --skip-test`.
- **Output lưu tại `/kaggle/working/lstm_output/`:** `best.pt`, `last.pt`, thư mục `tokenizers/` (`source.json`, `target.json`), `run_config.json`, `history.jsonl` và `train.log`.
- Nếu muốn chia thành nhiều phiên, gắn Output của phiên trước làm Input, trỏ biến `RESUME_CHECKPOINT` tới `lstm_output/last.pt`, tăng `EPOCHS` và chạy tiếp.

### Bước 2: Huấn luyện Transformer 256

Mở [`notebooks/train_transformer.ipynb`](notebooks/train_transformer.ipynb) trên Kaggle với **GPU T4 x2** và gắn Dataset Private `processed`.

- Cấu hình mặc định: `EPOCHS = 10`, `BATCH_SIZE = 32`, `D_MODEL = 256`, 4 tầng encoder/decoder, 8 head, FFN `1024`, `WARMUP_STEPS = 4000`, `PEAK_LR = 0.0005`, chạy AMP FP16 + `GradScaler`.
- Notebook tự tính mã băm SHA-256 cho cả 6 tệp dữ liệu và toàn bộ mã nguồn trong `src/`, `scripts/`, lưu vào `config.json`. Trong lúc train, `last.pt` được lưu mỗi 500 batch và cuối mỗi epoch; checkpoint tốt nhất chọn theo BLEU dev và xuất ra `model.safetensors`.
- **Output lưu tại `/kaggle/working/transformer_256_seed36/`:** `best.pt`, `last.pt`, `model.safetensors`, `source.json`, `target.json`, `config.json`, `training_history.json`, `epochs.csv`, `training.png` và `train.log`.
- Khi cần chạy tiếp từ phiên cũ, gắn Output cũ vào Input và đặt `RESUME_DIR` trỏ tới thư mục `transformer_256_seed36` cũ; notebook sẽ tự đối chiếu SHA-256 trước khi resume.

### Bước 3: Fine-tune EnViT5-base

Mở [`notebooks/finetune_envit5.ipynb`](notebooks/finetune_envit5.ipynb) trên Kaggle (chọn GPU, bật Internet để tải `VietAI/envit5-base` phiên bản `566dbc9`) và gắn Dataset Private `processed`.

- Cấu hình mặc định: `SEED = 36`, `EPOCHS = 3`, `MAX_LEN = 128`, `BATCH = 16`, `ACCUM = 2` (batch hiệu dụng 32), `LR = 3e-5`, warmup 6% rồi giảm tuyến tính. Nếu GPU hỗ trợ BF16 phần cứng (như A100) notebook tự bật BF16, ngược lại dùng FP32.
- Nếu chạy trên Kaggle T4 (16 GB VRAM) bị thiếu bộ nhớ, chỉnh `BATCH = 8` và `ACCUM = 4` ngay ở cell đầu để giữ nguyên batch hiệu dụng 32.
- Sau khi hoàn tất 3 epoch, notebook tự nạp lại checkpoint tốt nhất trong `best/` để chấm toàn bộ 10.000 câu test ở cả **Greedy** và **Beam 4**, ghi ra `results.csv` cùng định dạng với `scripts.compare_models`.
- **Output lưu tại `/kaggle/working/envit5_base_seed36/`:** thư mục `best/` (trọng số tốt nhất), `last.pt`, `config.json`, `history.json`, `completed.json`, `results.csv` và `train.log`.

### Bước 4: Chấm Beam Search và tổng hợp bảng, biểu đồ, attention

1. **Chấm test Greedy & Beam 4 cho LSTM và Transformer:**
   Chạy lệnh sau (trên một cell Kaggle GPU có gắn Output Bước 1, Bước 2 và `processed`, hoặc trên máy cá nhân) để xuất tệp `comparison_seed36/results.csv`:
   ```bash
   python -m scripts.compare_models \
     --lstm /duong/dan/lstm_output/best.pt \
     --transformer /duong/dan/transformer_256_seed36 \
     --data-dir /duong/dan/processed \
     --output-dir comparison_seed36 \
     --beam
   ```
   *(Nếu chỉ muốn dịch nhanh một câu tiếng Anh bất kỳ và xuất 2 ảnh attention `LSTM.png`, `Transformer.png`, thay `--beam` bằng `--sentence "I love reading interesting books and listening to classical music ."`.)*

2. **Chạy [`notebooks/acl_figures.ipynb`](notebooks/acl_figures.ipynb) trên Kaggle (GPU T4, Internet: On):**
   - Gắn đủ **5 nguồn Input** (notebook tự dò đường dẫn trong `/kaggle/input` và kiểm tra khớp SHA-256 tập test giữa cả ba mô hình):
     1. Dataset Private `processed`
     2. Output của `train_lstm.ipynb` (`lstm_output/`)
     3. Output của `train_transformer.ipynb` (`transformer_256_seed36/`)
     4. Output của `finetune_envit5.ipynb` (`envit5_base_seed36/` đầy đủ thư mục `best/`, hoặc tệp `envit5_finetuned.zip`)
     5. Thư mục chứa `comparison_seed36/results.csv` vừa tạo ở bước trên
   - Bấm **Run All**. Nếu muốn thử nhanh trước khi dịch đủ 10.000 câu test cho phần phân tích độ dài/lỗi, có thể đặt tạm `TEST_EVAL_LIMIT = 2000` ở cell cấu hình đầu tiên (để `None` cho bản chính thức).
   - **Output đóng gói tại `/kaggle/working/acl_report_assets.zip`** gồm đủ 4 thư mục dùng trực tiếp cho báo cáo:
     - `tables/`: `table_main_results.{csv,tex}`, `table_length_buckets.{csv,tex}`, `all_test_scores.csv`, `oov_and_length_stats.csv`, `greedy_check.csv`.
     - `figures/`: 6 biểu đồ (PDF + PNG) gồm `fig1_dev_bleu`, `fig2_training_loss`, `fig3_test_bleu_greedy_vs_beam`, `fig4_lr_schedules`, `fig5_bleu_by_length`, `fig6_oov_and_length_ratio`.
     - `error_analysis/`: `error_examples.csv` (ứng viên câu dịch tốt/xấu/OOV để đọc phân tích định tính).
     - `attention/`: bản đồ cross-attention của LSTM, Transformer 256 và EnViT5-base kèm file tổng hợp `attention_translations.csv`.

### Một vài lưu ý khi chạy trên Kaggle

- **Phiên bản `transformers` khi nạp lại EnViT5:** `acl_figures.ipynb` tự kiểm tra và cài `transformers==5.9.0`, `tokenizers==0.22.2` để nạp khớp checkpoint `envit5_base_seed36/best/`.
- **Lỗi tìm thấy nhiều hơn một nguồn dữ liệu/checkpoint trong `/kaggle/input`:** nếu bạn gắn nhiều phiên Output cũ cùng lúc, hãy điền đường dẫn cụ thể vào các biến ở cell đầu (`DATA_DIR`, `LSTM_DIR`, `TRANSFORMER_DIR`, `ENVIT5_DIR`, `COMPARISON_CSV`) thay vì để `None`.
- **Giới hạn 12 giờ/phiên của Kaggle:** cả ba notebook huấn luyện đều lưu `last.pt` định kỳ giữa epoch, nên nếu bị ngắt phiên chỉ cần Save Output hiện tại, gắn lại làm Input và điền biến resume (`RESUME_CHECKPOINT` hoặc `RESUME_DIR`) để chạy nối tiếp đúng tiến độ.
