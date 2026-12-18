# Dịch Anh–Việt bằng LSTM có attention và Transformer nhỏ

Dự án so sánh Seq2Seq LSTM dùng Bahdanau attention với Transformer encoder–decoder
trên cùng bộ dữ liệu và cùng từ điển. Đầu vào là câu tiếng Anh. Mỗi mô hình trả
về bản dịch tiếng Việt và bản đồ attention theo token.

## Tái tạo thí nghiệm

### 1. Cài môi trường

Dùng Python 3.11 hoặc 3.12. Chạy các lệnh dưới đây từ thư mục gốc của bản mã nộp.
Trên Linux hoặc macOS có thể dùng môi trường ảo như sau.

```bash
git clone https://github.com/DThanhTrung/neural-machine-translation-project.git
cd neural-machine-translation-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

Máy chỉ dùng CPU có thể thay lệnh cài thư viện bằng `bash install_cpu.sh`.
Cả hai script huấn luyện tự chọn CUDA khi PyTorch nhận diện GPU.

### 2. Chuẩn bị dữ liệu

- **IWSLT’15** nằm trong `data/raw/IWSLT_2015/`. Để chạy riêng IWSLT, dùng
  `python -m src.preprocessing.normalize_data --corpus IWSLT_2015` rồi sang bước 3.
  Kết quả đó thuộc thí nghiệm riêng, không so trực tiếp với bộ ghép.
- **PhoMT** dùng cho thí nghiệm ghép. Đăng nhập, chấp nhận điều kiện và tải từ
  [VinAI trên Hugging Face](https://huggingface.co/datasets/vinai/PhoMT).
  Theo [hướng dẫn của tác giả](https://github.com/VinAIResearch/PhoMT), chỉ dùng
  cho nghiên cứu hoặc giáo dục, không phân phối lại dữ liệu kể cả tập con hoặc
  bản đã xử lý. Trích dẫn [Doan et al., 2021](https://github.com/VinAIResearch/PhoMT)
  khi công bố kết quả. Không đưa tệp PhoMT hoặc ZIP có chứa PhoMT lên GitHub.

Giải nén PhoMT cục bộ. Đặt `PHOMT_DIR` trỏ đến thư mục có ba thư mục con
`train/`, `dev/`, `test/`, mỗi thư mục có hai tệp như `train/train.en.txt`
và `train/train.vi.txt`. Giữ thứ tự dòng gốc. Bản dùng tại đây có lần lượt
2.977.999, 18.719 và 19.151 dòng mỗi ngôn ngữ. Chỉ chạy lệnh lấy mẫu lần đầu.
Nếu đã có `data/raw/phomt_subset/`, chỉ cần chạy lệnh chuẩn hóa.

```bash
PHOMT_DIR=/duong/dan/toi/PhoMT
python -m scripts.build_iwslt_phomt --phomt-dir "$PHOMT_DIR"
python -m src.preprocessing.normalize_data
```

Xem [số cặp sau ghép](#huấn-luyện-chính-thức). Phần IWSLT được giữ nguyên.
Nếu chuẩn hóa khoảng trắng và bỏ phân biệt hoa thường, có 12 cặp song ngữ
chung giữa train và dev, 12 giữa train và test, 3 giữa dev và test.
Đây là hạn chế của phép đánh giá. Phần PhoMT thêm vào được lọc trùng cả hai vế.

### 3. Huấn luyện

Chạy từ đầu với các thư mục kết quả riêng. Hai mô hình dùng seed 36, cùng
tập train và tokenizer tách theo khoảng trắng, giữ token có tần suất từ 2.
Transformer tự xây lại hai từ điển từ train. Mỗi epoch chọn mô hình theo BLEU
greedy trên dev. LSTM dùng dev loss khi hòa điểm, Transformer giữ epoch đầu
đạt điểm cao nhất. Cả hai được cấu hình tối đa 10 epoch trong thí nghiệm này.

```bash
python -m scripts.build_tokenizers --en-path data/processed/train/train.en.txt --vi-path data/processed/train/train.vi.txt
python -m scripts.train_lstm --epochs 10 --batch-size 32 --max-decode-length 128 --select-by dev_bleu --log-every 250
python -m scripts.train --epochs 10 --batch-size 32 --output-dir checkpoints/transformer
```

Khi train từ đầu, hai script gom câu theo độ dài trong các nhóm xáo trộn với seed 36.
Batch được thu nhỏ cho các câu rất dài, giữ lại mọi mẫu. CUDA tự dùng BF16 khi hỗ trợ,
nếu không dùng FP16 với GradScaler. CPU giữ FP32. Đánh giá BLEU vẫn dùng FP32.
Có thể thử `--multi-gpu` trên nhiều GPU CUDA. Mặc định một GPU để tránh chi phí đồng bộ.

`last.pt` lưu sau mỗi 1.000 batch và cuối epoch. Đổi bằng `--save-every` (0 chỉ lưu cuối epoch).
Giữ cùng dữ liệu, seed, batch size và thiết bị khi dùng `--resume`. Transformer dùng lại
thư mục kết quả cũ. LSTM ghi vào thư mục mới và cần `best.pt` bên cạnh `last.pt` nếu đã chọn
được mô hình tốt nhất. Chỉ tiếp tục được từ tệp đã lưu thành công và còn truy cập được.
Không trộn checkpoint giữa các phiên bản có cách gom batch khác nhau.

### 4. Tạo bảng kết quả và bản đồ attention

```bash
python -m scripts.compare_models --beam
python -m scripts.compare_models --sentence "I love music ."
```

Lệnh đầu tạo `artifacts/outputs/comparison/results.csv` gồm mô hình, epoch
được chọn, số tham số, số câu test, độ rộng beam, giới hạn sinh và BLEU-4.
Bỏ `--beam` để chỉ chấm greedy. Beam 4 của LSTM xử lý từng câu nên tốn thời gian hơn.
Chấm trên toàn bộ test, dùng token tham chiếu gốc, phân biệt hoa thường, thang
0–100, thay precision bằng 1e-10 khi không có n-gram khớp. Mỗi mô hình sinh
tối đa 128 token kể cả EOS, không tính BOS. Transformer cộng 1 cho BOS khi gọi
`generate`. Script từ chối hai checkpoint có mapping từ điển khác nhau.

Lệnh thứ hai in hai bản dịch greedy và lưu `LSTM.png`, `Transformer.png` trong
cùng thư mục nếu có token nội dung. Hàng là token dự đoán, cột là token nguồn.
Transformer dùng trung bình cross-attention của các head ở tầng cuối. Để so sánh
nhiều câu, đặt `--output-dir` riêng cho từng câu. Dùng dấu câu tách rời như dữ liệu train.

Nếu dùng kết quả từ notebook, thêm `--lstm /path/lstm_output/best.pt` và
`--transformer /path/transformer_output` vào hai lệnh. Thư mục Transformer phải có
`model.safetensors`, `source.json`, `target.json` và `training_history.json`
từ cùng lần huấn luyện. Bảng chính thức cần được tạo từ hai lần train đầy đủ.
Các số liệu baseline IWSLT ở phần dưới chỉ là kết quả lịch sử.

## Kiến trúc


Transformer nhỏ trong `scripts/train.py` có 5 tầng encoder và 5 tầng decoder,
`d_model=64`, `d_ff=128` và 4 head (16 chiều mỗi head). Module
`src/modules/transformer/multi_head_attention.py` tự tính các phép chiếu Q/K/V,
scaled dot-product attention, padding mask, causal mask và phép ghép các head.
Khi gọi `decode(..., return_attention=True)`, cross-attention tầng cuối được
lấy trung bình theo head để vẽ bản đồ chú ý giữa câu đích và câu nguồn.

Khi tiếp tục huấn luyện, script đọc `num_heads` trong checkpoint và dùng 1 head
cho checkpoint cũ thiếu trường này. Khi nạp riêng `model.safetensors` của mô hình
nhỏ, lấy số head từ `metadata.model_dimensions` trong `training_history.json`.

```
neural-machine-translation-project/
├── configs/                        # File cấu hình tham số (hyperparameters)
│   └── lstm_config.yaml
├── data/                           # Dữ liệu (gitignore)
│   ├── raw/                        # IWSLT_2015/ và phomt_subset/
│   └── processed/                  # Dữ liệu đã chuẩn hóa
├── notebooks/                      # 4 notebook chạy trực tiếp trên Kaggle GPU
│   ├── finetune_envit5_kaggle.ipynb   # Fine-tune EnViT5-base trên Kaggle GPU
│   ├── train_lstm_kaggle.ipynb        # Huấn luyện LSTM trên Kaggle T4
│   ├── train_transformer_kaggle.ipynb # Huấn luyện Transformer 256 chiều trên Kaggle T4 ×2
│   └── reproduce_results_kaggle.ipynb # Chấm test, xuất bảng kết quả cuối & bản đồ attention
├── src/                            # Mã nguồn chính
│   ├── __init__.py
│   ├── preprocessing/              # Tiền xử lý dữ liệu
│   │   ├── __init__.py
│   │   └── normalize_data.py       # Chuẩn hóa song ngữ Anh–Việt
│   ├── data/                       # Xử lý dữ liệu & Tokenizer
│   │   ├── __init__.py
│   │   ├── tokenizer.py            # WordTokenizer: tokenize, encode, decode
│   │   ├── vocabulary.py           # Mapping token <-> ID và special token
│   │   ├── vocabulary_builder.py   # Xây vocab từ hai file train, min_freq=2
│   │   ├── tokenizer_storage.py    # Lưu/tải mapping bằng JSON
│   │   ├── tokenizer_export.py     # Xuất kết quả encode/decode ra JSONL
│   │   ├── tokenizer_protocol.py   # Giao diện tokenizer để loader sử dụng
│   │   ├── validation.py           # Kiểm tra vocabulary, special token và ID
│   │   ├── readers.py              # Đọc và kiểm tra cặp câu Anh–Việt
│   │   ├── dataset.py              # Encode và chuẩn bị từng mẫu
│   │   ├── batch.py                # Cấu trúc sample và batch mở rộng
│   │   ├── bucketing.py            # Gom batch theo độ dài trong các pool ngẫu nhiên
│   │   ├── collator.py             # Gom mẫu, padding và lấy độ dài
│   │   └── loader.py               # API tạo PyTorch DataLoader
│   ├── models/                     # Định nghĩa các mô hình mạng
│   │   ├── __init__.py
│   │   ├── lstm.py                 # Seq2Seq LSTM (Encoder, Decoder, Attention)
│   │   ├── lstm_config.py          # Dataclass cấu hình, kiểm tra ID/tham số
│   │   └── transformer.py          # Transformer encoder–decoder
│   ├── modules/                    # Các module thành phần của từng kiến trúc
│   │   ├── __init__.py
│   │   ├── lstm/                   # Encoder, Decoder, BahdanauAttention
│   │   └── transformer/            # PositionalEncoding, MultiHead/Self/CrossAttention, FFN, Encoder, Decoder
│   ├── inference/                  # Wrapper suy luận cho câu chữ
│   │   ├── __init__.py
│   │   └── lstm_translator.py      # Wrapper nhận câu chữ, trả ID/attention dự đoán
│   ├── training/                   # Vòng lặp huấn luyện & checkpoint
│   │   ├── __init__.py
│   │   ├── trainer.py              # Class Trainer tổng quát (train, validation, checkpoint)
│   │   └── lstm_checkpoint.py      # Lưu model + cấu hình + hai vocabulary + optimizer
│   └── evaluation/                 # Đánh giá & Trực quan hóa
│       ├── __init__.py
│       ├── metrics.py              # Tính toán corpus-level BLEU score
│       └── visualization.py        # Vẽ ma trận attention
├── scripts/                        # Script thực thi (train, eval, tiện ích)
│   ├── __init__.py
│   ├── build_tokenizers.py         # CLI xây tokenizer từ hai đường dẫn train
│   ├── export_tokenizer.py         # CLI xuất ID/câu decode ra file
│   ├── preview_data.py             # Chạy thử loader trên dữ liệu thật
│   ├── build_iwslt_phomt.py        # Tạo mẫu PhoMT từ nguồn đầy đủ
│   ├── compare_models.py           # BLEU và attention cho hai mô hình
│   ├── train_lstm.py               # Huấn luyện LSTM
│   ├── translate_lstm.py           # Dịch 1 câu bằng LSTM và xuất attention PNG
│   ├── train_phomt_segments.py     # Huấn luyện PhoMT chia phiên
│   ├── benchmark_phomt_lstm.py     # Benchmark tốc độ LSTM trên PhoMT
│   ├── compare_phomt_decode_lengths.py
│   ├── evaluate_phomt_beam_search.py
│   ├── evaluate_phomt_lstm_run.py
│   ├── train.py                    # Huấn luyện Transformer
│   └── utils.py
├── tests/                          # Unit tests cho các module
│   ├── test_bucketing.py
│   ├── test_compare_models.py
│   ├── test_dataset.py
│   ├── test_lstm.py
│   ├── test_preprocessing.py
│   ├── test_transformer.py
│   ├── test_transformer_warmup.py
│   ├── test_metrics.py
│   ├── test_tokenizer.py
│   └── test_tokenizer_export.py
├── INTERFACES.md                   # Hợp đồng tích hợp tokenizer, model và metrics
├── install_cpu.sh                  # Script cài PyTorch CPU
├── requirements.txt                # Thư viện phụ thuộc
├── README.md
└── .gitignore
```

## Tokenizer và vocabulary (giai đoạn 1)

`WordTokenizer` dùng `text.split()`: không lowercase, không tự tách dấu câu,
không dùng BPE. Với tiếng Việt, đây là mức âm tiết theo khoảng trắng. Phần
tiền xử lý của Vũ cần đưa dữ liệu về cùng chuẩn, ví dụ `hello , world` để dấu
phẩy là một token; câu mới khi inference cũng cần qua cùng chuẩn hóa.

| Module | Thành phần | Trách nhiệm |
| --- | --- | --- |
| `src/data/vocabulary.py` | `Vocabulary` | Mapping hai chiều cố định, ID liên tiếp và special token |
| `src/data/vocabulary_builder.py` | `VocabularyBuilder`, `build_tokenizers` | Đếm token từ train, lọc tần suất và xây hai vocab riêng |
| `src/data/tokenizer.py` | `WordTokenizer` | Tách token, encode ID, decode token/câu |
| `src/data/tokenizer_storage.py` | `TokenizerStorage` | Save/load mapping và cấu hình bằng JSON UTF-8 |
| `src/data/tokenizer_export.py` | `TokenizerFileExporter` | Xuất kết quả chuyển đổi từng câu ra JSONL |

`build_tokenizers(en_path, vi_path, min_freq=2)` kiểm tra hai file train đúng
alignment, bỏ cả cặp trống rồi đếm tần suất riêng cho mỗi ngôn ngữ. Chỉ giữ
token xuất hiện từ 2 lần. ID thông thường được sắp theo tần suất giảm dần,
hòa thì theo thứ tự Unicode; sau đó append `<pad>`, `<s>`, `</s>`, `<unk>`,
`<mask>` theo đúng thứ tự. Không đưa các chuỗi special token nguyên văn vào
corpus nội dung, vì chúng được dành riêng cho pipeline.

CLI nhận **hai đường dẫn train**. Ví dụ chạy bằng dữ liệu đang có trong repo:

```bash
python -m scripts.build_tokenizers --en-path data/processed/train/train.en.txt --vi-path data/processed/train/train.vi.txt --min-freq 2
```

Không dùng dev/test để xây từ điển. Giữ đúng mapping đi kèm checkpoint
vì mỗi hàng embedding ứng với một ID cố định.

Mặc định tạo `artifacts/tokenizers/source.json` và `target.json` (thay đổi bằng
`--output-dir`). Đây là file sinh được nên đã gitignore. Mỗi JSON chứa
`format_version`, `tokenization`, `min_freq`, `id_to_token`. Vị trí trong danh
sách chính là ID; load khôi phục đúng thứ tự mà không fit hoặc sắp xếp lại.
`min_freq=null` chỉ dành cho vocabulary được khởi tạo thủ công; CLI xây từ
train lưu ngưỡng thực tế. Model/checkpoint cần đi kèm đúng hai JSON đã dùng.

```python
from src.data import TokenizerStorage, build_tokenizers

# Fit một lần từ train:
source_tokenizer, target_tokenizer = build_tokenizers(en_path, vi_path, min_freq=2)
TokenizerStorage.save(source_tokenizer, "artifacts/tokenizers/source.json")
TokenizerStorage.save(target_tokenizer, "artifacts/tokenizers/target.json")

# Những lần chạy sau, bao gồm dev/test/inference, chỉ load:
source_tokenizer = TokenizerStorage.load("artifacts/tokenizers/source.json")
target_tokenizer = TokenizerStorage.load("artifacts/tokenizers/target.json")

source_ids = source_tokenizer.encode("I love learning .")
# Sau khi model sinh pred_ids tiếng Việt:
# predicted_text = target_tokenizer.decode(pred_ids)
# predicted_tokens = target_tokenizer.decode_tokens(pred_ids)
```

`encode(text)` trả `list[int]` nội dung, từ OOV thành `unk_id`; không chèn
BOS/EOS/PAD. `decode_tokens(ids)` trả `list[str]`, bỏ BOS/PAD/MASK, dừng tại
EOS và giữ `<unk>`. `decode(ids)` nối chúng thành chuỗi bằng một dấu cách.
Chấp nhận một dãy ID hoặc tensor 1D CPU/GPU, không nhận cả batch; duyệt từng
hàng khi decode batch. ID không hợp lệ trước EOS sẽ báo lỗi. Decode không
khôi phục được từ OOV ban đầu hoặc khoảng trắng nguyên bản.

### Xuất kết quả encode/decode ra file

Hai JSON trong `artifacts/tokenizers/` lưu **mapping**. Để lưu **kết quả chuyển
đổi từng câu**, dùng `TokenizerFileExporter` hoặc CLI sau (chạy sau khi build
tokenizer):

```bash
python -m scripts.export_tokenizer encode --tokenizer artifacts/tokenizers/source.json --input data/processed/dev/dev.en.txt --output artifacts/outputs/dev.en.encoded.jsonl
python -m scripts.export_tokenizer decode --tokenizer artifacts/tokenizers/source.json --input artifacts/outputs/dev.en.encoded.jsonl --output artifacts/outputs/dev.en.decoded.jsonl
python -m scripts.export_tokenizer encode --tokenizer artifacts/tokenizers/target.json --input data/processed/dev/dev.vi.txt --output artifacts/outputs/dev.vi.encoded.jsonl
python -m scripts.export_tokenizer decode --tokenizer artifacts/tokenizers/target.json --input artifacts/outputs/dev.vi.encoded.jsonl --output artifacts/outputs/dev.vi.decoded.jsonl
```

JSONL là UTF-8, mỗi dòng là một object JSON độc lập:

```json
{"text": "I learn .", "ids": [10, 20, 30]}
```

File decoded có schema `{"ids": [...], "text": "..."}`. ID trong ví dụ là
minh họa; kết quả thực tế theo mapping đã load. Decode cũng nhận file dự đoán
của model nếu mỗi dòng chứa `{"ids": [...]}`. Phải dùng đúng tokenizer đã
encode/sinh ID; decode không dịch ngôn ngữ.

```python
from src.data import TokenizerFileExporter, TokenizerStorage

tokenizer = TokenizerStorage.load("artifacts/tokenizers/source.json")
exporter = TokenizerFileExporter(tokenizer)
count = exporter.encode_file("sentences.txt", "artifacts/outputs/encoded.jsonl")
exporter.decode_file("artifacts/outputs/encoded.jsonl", "artifacts/outputs/decoded.jsonl")
```

File encode giữ nguyên số/thứ tự dòng, kể cả câu trống (ID `[]`), để không lệch
alignment. Khác với reader huấn luyện, exporter không tự loại cặp trống.
`encode()`/`decode()` gốc vẫn chỉ chuyển đổi trong bộ nhớ; chức năng ghi file
nằm ở module riêng để loader không ghi file mỗi lần lấy mẫu.

Đầu ra đã tồn tại cần `--overwrite` (API: `overwrite=True`); input và output
không được cùng đường dẫn. Nếu lỗi JSON/ID hoặc encode ở một dòng, thông báo
có số dòng và output cũ được giữ nguyên. Output mới chỉ được thay vào khi
toàn bộ thao tác thành công. Các file sinh trong `artifacts/outputs/` không
được tự đưa lên Git.

## Dataset loader

Loader trả về `(src, tgt)` để dùng chung cho LSTM và Transformer:

- `src`: tensor `torch.long` trên CPU, shape `[batch_size, source_length]`.
- `tgt`: tensor `torch.long` trên CPU, shape `[batch_size, target_length]`, gồm
  `<s>`, nội dung câu đích và `</s>`.
- Hai phía được padding bên phải theo câu dài nhất trong batch, dùng PAD ID
  riêng của từng tokenizer. PAD ID không nhất thiết bằng `0`.
- Loader không dịch chuyển câu đích, tạo attention mask hoặc chuyển dữ liệu lên GPU.
  Trainer hiện tại tách `tgt[:, :-1]` và `tgt[:, 1:]`; mô hình/trainer phụ trách mask.

### Phân chia trách nhiệm

| Module | Thành phần | Trách nhiệm |
| --- | --- | --- |
| `src/data/readers.py` | `ParallelTextReader` | Đọc và kiểm tra hai file song ngữ, bỏ cặp trống |
| `src/data/tokenizer_protocol.py` | `TokenizerProtocol` | Mô tả giao diện tokenizer cần cung cấp |
| `src/data/validation.py` | `TokenizerValidator` | Kiểm tra metadata tokenizer và ID trước embedding |
| `src/data/dataset.py` | `TranslationDataset` | Encode một mẫu và thêm BOS/EOS cho câu đích |
| `src/data/batch.py` | `TranslationSample`, `TranslationBatch` | Cấu trúc mẫu và schema batch mở rộng |
| `src/data/collator.py` | `TranslationCollator` | Gom mẫu và padding batch |
| `src/data/loader.py` | `create_dataloader` | Kết nối các thành phần bằng PyTorch DataLoader |

### Giao diện tokenizer

Truyền riêng tokenizer tiếng Anh và tokenizer tiếng Việt. Mỗi tokenizer cung cấp:

```python
tokenizer.encode(text: str) -> list[int]
tokenizer.pad_id: int
tokenizer.bos_id: int  # <s>
tokenizer.eos_id: int  # </s>
tokenizer.unk_id: int
tokenizer.vocab_size: int  # Gồm toàn bộ special token
```

`encode()` chỉ trả ID nội dung: không thêm BOS/EOS hoặc padding; tự ánh xạ từ
không có trong vocabulary sang `<unk>`. Tokenizer không cần kế thừa class của
loader, chỉ cần cung cấp đúng giao diện. Nếu tokenizer của nhóm dùng tên hàm
khác, viết adapter cho giao diện này.

Model phải dùng `tokenizer.vocab_size` để khởi tạo embedding; không dùng số
dòng của file vocabulary trước khi append special token. Nếu tokenizer có
`__len__`, `len(tokenizer)` phải bằng `vocab_size`. Loader kiểm tra ID nằm
trong phạm vi này và không cho phép `encode()` chèn PAD/BOS/EOS.

Vocabulary được xây riêng bằng `build_tokenizers()` từ train (`min_freq=2`),
sau đó tái sử dụng nguyên trạng cho validation/test. `TokenizerStorage` phụ
trách lưu/tải mapping. Loader không tự xây vocabulary, không chèn `<mask>`
vào câu và không thay đổi ID đã lưu.

### Sử dụng với tokenizer của nhóm

Sau khi đã tạo hoặc tải `source_tokenizer` và `target_tokenizer`:

```python
from src.data import create_dataloader

train_loader = create_dataloader(
    source_path="data/processed/train/train.en.txt",
    target_path="data/processed/train/train.vi.txt",
    source_tokenizer=source_tokenizer,
    target_tokenizer=target_tokenizer,
    batch_size=64,
    shuffle=True,
    seed=36,
)

validation_loader = create_dataloader(
    source_path="data/processed/dev/dev.en.txt",
    target_path="data/processed/dev/dev.vi.txt",
    source_tokenizer=source_tokenizer,
    target_tokenizer=target_tokenizer,
    batch_size=64,
    shuffle=False,
)

for src, tgt in train_loader:
    # Chuyển thiết bị tại trainer, không thực hiện trong Dataset/collator.
    src, tgt = src.to(device), tgt.to(device)
    decoder_input = tgt[:, :-1]
    labels = tgt[:, 1:]
    # criterion = CrossEntropyLoss(ignore_index=target_tokenizer.pad_id)
```

Với test, dùng `data/processed/test/test.en.txt` và `test.vi.txt`, giữ
`shuffle=False`. Mặc định giữ batch cuối dù ít mẫu hơn `batch_size`.

Mỗi file chứa một câu trên một dòng, mã hóa UTF-8 (có thể có BOM). Hai file phải
có cùng số dòng; nếu lệch, reader báo lỗi kèm dòng đầu tiên không khớp. Nếu một
phía trống, bỏ cả cặp để giữ alignment. Không tự giải mã HTML entity, lowercase,
lọc câu dài, loại trùng hoặc chia lại tập: các bước chuẩn hóa đó thuộc pipeline
tiền xử lý chung của nhóm.

Để xem thống kê số cặp bị loại:

```python
from src.data import ParallelTextReader

reader = ParallelTextReader("data/processed/train/train.en.txt", "data/processed/train/train.vi.txt")
pairs = reader.read()
print(reader.stats)  # total_pairs, skipped_empty_pairs; có thêm thuộc tính kept_pairs
```

`num_workers=0` là mặc định để dễ chạy trên Windows. Nếu tăng giá trị này, đặt
code khởi chạy trong `if __name__ == "__main__":` và bảo đảm tokenizer có thể
pickle. Cùng seed và cùng cấu hình tạo lại loader sẽ cho cùng thứ tự shuffle;
khi duyệt lại cùng loader, thứ tự train thay đổi qua mỗi epoch.

### Batch mở rộng (tùy chọn)

Truyền `return_metadata=True` vào `create_dataloader()` để nhận dict gồm
`src`, `tgt`, `src_len`, `tgt_len`. Lengths là CPU `LongTensor[B]`, lấy trước
padding; `tgt_len` bao gồm BOS/EOS. Batch không sort theo độ dài, vì vậy dùng
`enforce_sorted=False` khi gọi `pack_padded_sequence`.

Truyền `return_tokens=True` để tự bật batch mở rộng và thêm `src_tokens`,
`tgt_tokens`. Chế độ này yêu cầu tokenizer cung cấp `tokenize(text) -> list[str]`
nhất quán với `encode()`. Danh sách token chữ giữ từ OOV và không chứa
BOS/EOS/PAD; token và ID vẫn đi cùng nhau khi shuffle.

Chế độ mặc định không đổi: `(src, tgt)`. Xem [INTERFACES.md](INTERFACES.md)
để biết schema, ví dụ embedding/LSTM và quy tắc tích hợp training/attention.

### Chạy thử và kiểm tra

Chạy từ thư mục gốc repo, trong môi trường đã cài PyTorch:

```bash
python -m scripts.build_tokenizers --en-path data/processed/train/train.en.txt --vi-path data/processed/train/train.vi.txt
python -m scripts.preview_data --batch-size 4
python -m scripts.preview_data --batch-size 4 --return-tokens
python -m unittest discover -s tests -v
```

Script preview load hai JSON tokenizer thật, không dùng adapter vocabulary cũ
và không tự fit lại. Chọn vị trí JSON bằng `--tokenizer-dir`. Mặc định preview
tập train đã ghép; để xem dữ liệu khác, truyền cả `--source-path` và
`--target-path`. Preview in thống kê, batch, encode/decode và thử embedding.
Chỉ xây vocabulary từ tập train đã chuẩn hóa.

## LSTM có attention (giai đoạn 2)

`Seq2SeqLSTM` nhận tensor ID nguồn/đích, sở hữu embedding riêng cho hai ngôn
ngữ và trả logits thô cho CrossEntropyLoss. Đây là encoder/decoder LSTM một
chiều có Bahdanau attention. Dùng các primitive `nn.LSTM`, `nn.Embedding`,
`nn.Linear`; nhóm tự viết kiến trúc seq2seq, attention và vòng giải mã.

| File/class | Trách nhiệm và API |
| --- | --- |
| `src/models/lstm_config.py` / `LSTMConfig` | Cấu hình và kiểm tra kích thước/special ID |
| `src/modules/lstm/encoder.py` / `LSTMEncoder.forward` | Embedding nguồn, packing theo độ dài, output và `(hidden, cell)` |
| `src/modules/lstm/attention.py` / `BahdanauAttention.forward` | Additive attention, che padding nguồn trước softmax |
| `src/modules/lstm/decoder.py` / `LSTMDecoder.forward_step` | Một bước LSTM, context và projection ra vocab đích |
| `src/models/lstm.py` / `Seq2SeqLSTM.forward` | Teacher forcing hoàn toàn, logits `[B,T,V_vi]` |
| `src/models/lstm.py` / `Seq2SeqLSTM.generate` | Greedy batch, ID `[B,L]` và attention `[B,L,S]` |
| `src/inference/lstm_translator.py` / `LSTMTranslator` | API `generate(sentence: str) -> list[int]` theo biên bản |
| `src/training/lstm_checkpoint.py` / `LSTMCheckpoint` | Lưu/tải weights, model config, hai vocabulary, epoch và optimizer state |

Huấn luyện dùng lại `Trainer` của nhóm: nhận `(src, tgt)` hoặc batch dict,
tách `decoder_input=tgt[:, :-1]`, `labels=tgt[:, 1:]`. Loss là
`CrossEntropyLoss(ignore_index=tgt_pad_id)`, optimizer AdamW, có gradient
clipping. Loss mỗi epoch được tính theo số token hợp lệ, không trung bình
các batch có độ dài khác nhau với trọng số bằng nhau.

Source phải padding bên phải, mỗi câu có ít nhất một token. Model tự tính
độ dài từ PAD ID nguồn khi không truyền `src_lengths`; nếu truyền lengths
thì phải khớp. `pack_padded_sequence(enforce_sorted=False)` giữ thứ tự batch.
Target PAD ID lấy từ tokenizer Việt; không dùng chung PAD ID giữa hai vocab.

Khi generate, model tạm bật eval/no_grad rồi khôi phục trạng thái train/eval
của caller. Bắt đầu bằng BOS, cấm sinh PAD/BOS/MASK trước EOS. Mỗi câu dừng
riêng khi gặp EOS; các bước dư được PAD và attention bằng 0. ID trả về không
có BOS, có EOS nếu đã sinh; khi chạm max_len không tự thêm EOS giả. Trọng số
attention cùng chiều với ID dự đoán, gồm cả hàng EOS; bỏ hàng đó khi vẽ token chữ.
LSTM cũng hỗ trợ beam search và top-p sampling.

### Huấn luyện chính thức

Chuẩn bị dữ liệu đã chuẩn hóa đúng cấu trúc:

```text
data/processed/
├── train/train.en.txt, train.vi.txt
├── dev/dev.en.txt, dev.vi.txt
└── test/test.en.txt, test.vi.txt
```

Chạy `python -m src.preprocessing.normalize_data` từ thư mục gốc để chuẩn hóa
`data/raw/IWSLT_2015/` và `data/raw/phomt_subset/`. Mỗi split giữ nguyên thứ tự
IWSLT rồi nối các cặp PhoMT cùng split. Chạy lại sẽ thay thế sáu tệp đã xử lý.
Cả LSTM và Transformer mặc định dùng `data/processed/`. Chỉ xây từ điển từ train.

| Split | IWSLT (dòng) | PhoMT bổ sung | Cặp hợp lệ |
| --- | ---: | ---: | ---: |
| Train | 133.317 | 148.900 | 282.066 |
| Dev | 1.553 | 13.447 | 15.000 |
| Test | 1.268 | 8.732 | 10.000 |

Loader bỏ qua 151 cặp có dòng trống trong train IWSLT. Mẫu PhoMT dùng seed 36
và loại câu trùng một trong hai ngôn ngữ sau chuẩn hóa.

```bash
python -m scripts.build_tokenizers --en-path data/processed/train/train.en.txt --vi-path data/processed/train/train.vi.txt
python -m scripts.train_lstm --data-dir data/processed --tokenizer-dir artifacts/tokenizers --run-dir artifacts/lstm --select-by dev_bleu --max-decode-length 128
```

Thiết lập trong `configs/lstm_config.yaml`: embedding/hidden 256, một tầng,
dropout 0.1, AdamW lr=0.001, batch 32, 10 epoch. Đây là cấu hình khởi đầu,
chưa được tinh chỉnh cho chất lượng dịch. Có thể override bằng CLI; dùng
`python -m scripts.train_lstm --help` để xem. Script mặc định một CPU thread;
chọn `--threads`, `--device cpu/cuda/auto` theo môi trường.

Lần chạy baseline riêng IWSLT15 dùng 133.166 cặp train, 1.553 cặp dev và 1.268 cặp
test. Xây tokenizer từ train đã chuẩn hóa như lệnh trên, rồi chạy:

```bash
python -m src.preprocessing.normalize_data --corpus IWSLT_2015 --output-dir data/iwslt-only
python -m scripts.build_tokenizers --en-path data/iwslt-only/train/train.en.txt --vi-path data/iwslt-only/train/train.vi.txt --output-dir artifacts/tokenizers-iwslt
python -m scripts.train_lstm --data-dir data/iwslt-only --tokenizer-dir artifacts/tokenizers-iwslt --run-dir artifacts/lstm-iwslt-baseline --device cpu --threads 2 --epochs 1 --batch-size 8 --embedding-dim 128 --hidden-dim 128 --max-decode-length 40 --tensorboard
```

Checkpoint baseline lịch sử với seed 42 (trước khi đổi mặc định sang 36) và giới hạn 40 token cho dev BLEU `0.11499`
và test BLEU `0.12434` khi chấm lại bằng câu tham chiếu gốc. File kết quả
lịch sử ghi `0.11656` và `0.12567` theo cách cũ, dùng tham chiếu decode từ ID.

Output trong run-dir (gitignore):

- `run_config.json`: cấu hình thực tế, đường dẫn và số mẫu sử dụng.
- `history.jsonl`: train loss, dev loss, dev BLEU và thời gian train/dev từng epoch.
- `best.pt`: checkpoint tốt nhất theo `--select-by`; `last.pt` lưu tiến độ gần nhất, kể cả giữa epoch.
- `results.json`: loss/BLEU test của best checkpoint, chỉ đánh giá sau chọn model.
- `tensorboard/`: file `events.out.tfevents...` khi có `--tensorboard`. Giữ thư mục
  này để chia sẻ log với giảng viên. Mở bằng `tensorboard --logdir <run-dir>/tensorboard`.

BLEU dùng các token tham chiếu gốc từ loader (`return_tokens=True`), trước khi
ánh xạ từ ngoài vocabulary thành `<unk>`. JSON lưu thang **0–1** và
`bleu_reference: "original_target_tokens"`; TensorBoard hiển thị BLEU trên
thang **0–100**. So sánh các lượt chạy với cùng dữ liệu tham chiếu và cách tính.
Checkpoint đóng gói vocabulary nên dịch không phụ thuộc JSON tokenizer nằm
ngoài. `--resume` khôi phục model, hai vocabulary và trạng thái AdamW từ
checkpoint mới nhất. Chỉ định một thư mục kết quả mới để giữ lịch sử cũ.

Ví dụ tiếp tục từ `last.pt` ở cuối epoch 1, chạy thêm epoch 2 và 3:

```bash
python -m scripts.train_lstm --resume artifacts/lstm-iwslt-baseline/last.pt --data-dir data/iwslt-only --run-dir artifacts/lstm-iwslt-resume --epochs 3 --batch-size 8 --max-decode-length 60 --select-by dev_bleu --log-every 250 --device auto --tensorboard
```

`--epochs` là số thứ tự epoch cuối cùng. Khi tiếp tục từ `last.pt` mới, script khôi phục điểm tốt nhất và sao chép `best.pt` nếu đã có. Với checkpoint cũ thiếu thông tin tiến độ, script chấm lại trên dev và ghi dòng `resume_baseline`. `--select-by dev_bleu` chọn BLEU dev cao nhất và dùng
dev loss để xử lý trường hợp bằng điểm. Checkpoint `last.pt` ghi cả vị trí trong epoch.

### Chạy kiểm tra nhanh bằng dữ liệu đã ghép

Lệnh này chỉ thử pipeline trên một tập nhỏ, không phải kết quả thí nghiệm cuối:

```bash
python -m scripts.build_tokenizers --en-path data/processed/train/train.en.txt --vi-path data/processed/train/train.vi.txt
python -m scripts.train_lstm --data-dir data/processed --run-dir artifacts/lstm-smoke --epochs 1 --batch-size 4 --embedding-dim 16 --hidden-dim 32 --max-decode-length 12 --train-limit 16 --eval-limit 8
python -m scripts.translate_lstm --checkpoint artifacts/lstm-smoke/best.pt --sentence "I love learning ." --max-len 12 --attention-output artifacts/lstm-smoke/attention.png
```

`results.json` đánh dấu `limited_run=true` khi dùng giới hạn mẫu. CLI dịch
chuẩn hóa câu mới bằng `normalize_english_text` giống preprocessing của nhóm;
ví dụ trên chỉ kiểm tra kỹ thuật. Dùng dữ liệu chuẩn hóa nhất quán
và train đủ trước khi đánh giá bản dịch. Lệnh dịch in ID/text và có thể lưu PNG
attention, cắt đúng hàng EOS/PAD. Nếu mô hình sinh EOS ngay, bản dịch rỗng và
không có nội dung để vẽ.

```python
from src.training.lstm_checkpoint import LSTMCheckpoint
from src.inference import LSTMTranslator
from src.preprocessing.normalize_data import normalize_english_text

loaded = LSTMCheckpoint.load("artifacts/lstm/best.pt", device="cpu")
translator = LSTMTranslator(loaded.model, loaded.source_tokenizer,
                            loaded.target_tokenizer, normalizer=normalize_english_text)
pred_ids = translator.generate("I love learning .")
text = loaded.target_tokenizer.decode(pred_ids)  # Tiếng Việt
```

### Notebook huấn luyện và đánh giá trên Kaggle

Cả 4 notebook trong `notebooks/` đều chạy trực tiếp trên **Kaggle GPU** và **tự động `git clone` mã nguồn từ GitHub** vào `/tmp/nmt_repo` nên **không phụ thuộc vào `nmt_source.zip` hay `nmt_transformer_t4.zip`**. Chỉ cần bật **Internet: On** và gắn Dataset riêng tư chứa dữ liệu `processed` (`train/`, `dev/`, `test/` hoặc `processed.zip`, giữ riêng tư PhoMT).

- [Train LSTM (Kaggle T4)](notebooks/train_lstm_kaggle.ipynb): gắn Dataset `processed`, chạy `scripts.train_lstm --skip-test` (10 epoch, seed 36) và lưu Output tại `/kaggle/working/lstm_output/`.
- [Train Transformer 256 (Kaggle T4 ×2)](notebooks/train_transformer_kaggle.ipynb): gắn Dataset `processed`, chạy `scripts.train --d-model 256 --warmup-steps 4000 --peak-lr 0.0005 --multi-gpu` (4 tầng, 8 head, FFN 1024, batch tổng 32) và lưu Output tại `/kaggle/working/transformer_256_seed36/`. Hỗ trợ `RESUME_DIR` để chạy tiếp qua nhiều phiên.
- [Fine-tune EnViT5-base (Kaggle GPU)](notebooks/finetune_envit5_kaggle.ipynb): gắn Dataset `processed`, tải [VietAI/envit5-base](https://huggingface.co/VietAI/envit5-base), fine-tune 3 epoch (effective batch 32, seed 36, warmup 6%), chấm test (Greedy & Beam 4) và lưu `best/`, `results.csv`, `config.json` tại `/kaggle/working/envit5_base_seed36/`.
- [Kết quả cuối cùng (Kaggle GPU)](notebooks/reproduce_results_kaggle.ipynb): gắn Output của LSTM, Output của Transformer 256, Dataset `processed` (và tùy chọn Output của EnViT5-base). Tự đối chiếu seed 36 + SHA-256 tập test, chạy `scripts.compare_models --beam`, xuất bảng tổng hợp `main_table.csv` và vẽ bản đồ attention trong `/kaggle/working/comparison_seed36/`.
