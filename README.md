# neural-machine-translation-project

Implementation of seq2seq attention (LSTM) and Transformers from scratch to translate from English to Vietnamese.

Cấu trúc tổng thể dự kiến của dự án được mô tả dưới đây. Nhánh
`huy-dataset-loader` chứa tokenizer/loader giai đoạn 1 và seq2seq LSTM có
attention giai đoạn 2. Nhánh đã tích hợp `main`, gồm preprocessing, Trainer,
metrics và phần Transformer của nhóm. Transformer và các script chung cũ còn
các phần chưa triển khai; chạy LSTM bằng `scripts.train_lstm`/`scripts.translate_lstm`.

```
neural-machine-translation-project/
├── configs/                  # File cấu hình tham số (hyperparameters)
│   ├── lstm_config.yaml
│   └── transformer_config.yaml
│   └── general_config.yaml
├── data/                     # Thư mục chứa dữ liệu
│   ├── raw/                  # Dữ liệu gốc (vi-en)
│   └── processed/            # Dữ liệu đã tokenize, lưu dạng tensor/pickle
├── src/                      # Mã nguồn chính
│   ├── __init__.py
│   ├── preprocessing/        # Tiền xử lý dữ liệu
│   │   ├── __init__.py
│   │   └── normalize_data.py # Chuẩn hóa song ngữ anh - việt và cấu trúc câu
│   ├── data/                 # Xử lý dữ liệu & Tokenizer
│   │   ├── __init__.py
│   │   ├── tokenizer.py      # WordTokenizer: tokenize, encode, decode
│   │   ├── vocabulary.py     # Mapping token <-> ID và special token
│   │   ├── vocabulary_builder.py # Xây vocab từ hai file train, min_freq=2
│   │   ├── tokenizer_storage.py # Lưu/tải mapping bằng JSON
│   │   ├── tokenizer_export.py # Xuất kết quả encode/decode ra JSONL
│   │   ├── tokenizer_protocol.py # Giao diện tokenizer để loader sử dụng
│   │   ├── validation.py     # Kiểm tra vocabulary, special token và ID
│   │   ├── readers.py        # Đọc và kiểm tra cặp câu Anh–Việt
│   │   ├── dataset.py        # Encode và chuẩn bị từng mẫu
│   │   ├── batch.py          # Cấu trúc sample và batch mở rộng
│   │   ├── collator.py       # Gom mẫu, padding và lấy độ dài
│   │   └── loader.py         # API tạo PyTorch DataLoader
│   ├── models/               # Định nghĩa các mô hình mạng
│   │   ├── __init__.py
│   │   ├── lstm.py		        # Seq2Seq LSTM (Encoder, Decoder, Attention)
│   │   ├── lstm_config.py     # Dataclass cấu hình, kiểm tra ID/tham số
│   │   └── transformer.py    # Transformer (Multi-Head Attention, Positional Encoding, etc.)
│   ├── modules/              # Các module phụ trợ
│   │   ├── __init__.py
│   │   ├── beam_search.py    # Thuật toán Beam Search cho inference
│   │   └── embedding.py      # Thuật toán Embedding từ trước khi đưa vào mô hình
│   │   ├── lstm/             # Các module phụ trợ của riêng mô hình LSTM (Encoder, Decoder, Attention của LSTM, …)
│   │   ├── transformer/      # Các module phụ trợ của riêng mô hình Transformers (Positional Embedding, Self Attention, Cross Attention, FFN, Layer Norm, Activation, …)
│   ├── inference/
│   │   ├── __init__.py
│   │   └── lstm_translator.py # Wrapper nhận câu chữ, trả ID dự đoán
│   ├── training/             # Vòng lặp huấn luyện & tối ưu
│   │   ├── __init__.py
│   │   ├── trainer.py        # Class Trainer tổng quát (train, validation, checkpoint)
│   │   ├── lstm_checkpoint.py # Lưu model + cấu hình + hai vocabulary + optimizer
│   │   └── optimizer.py      # Optimizer & Learning Rate Scheduler (vd: Noam Scheduler)
│   └── evaluation/           # Đánh giá & Trực quan hóa
│       ├── __init__.py
│       ├── metrics.py        # Tính toán BLEU score (SacreBLEU / NLTK)
│       └── visualization.py  # Vẽ ma trận attention so sánh giữa 2 mô hình
├── scripts/                  # Script chạy thực thi
│   ├── __init__.py
│   ├── build_tokenizers.py   # CLI xây tokenizer từ hai đường dẫn train
│   ├── export_tokenizer.py   # CLI xuất ID/câu decode ra file
│   ├── preview_data.py       # Chạy thử loader và embedding trên dữ liệu thật
│   ├── train_lstm.py         # Huấn luyện LSTM, chọn checkpoint theo dev loss
│   ├── translate_lstm.py     # Dịch câu với checkpoint, xuất attention map
│   ├── train.py              # Huấn luyện mô hình
│   └── inference.py          # Dịch câu và xuất ma trận attention
├── tests/                    # Unit tests cho các module
│   ├── test_dataset.py        # Kiểm thử reader, dataset và batch loader
│   ├── test_lstm.py           # Forward/backward, attention, generation, overfit và checkpoint
│   ├── test_tokenizer.py      # Kiểm thử tokenizer, JSON và tích hợp loader
│   └── test_tokenizer_export.py # Kiểm thử xuất file encode/decode
├── artifacts/tokenizers/      # JSON sinh cục bộ, được gitignore
├── artifacts/outputs/         # Kết quả encode/decode JSONL, được gitignore
├── INTERFACES.md              # Hợp đồng tích hợp tokenizer, model và metrics
├── requirements.txt          # Các thư viện phụ thuộc (torch, nltk, matplotlib, pyyaml, transformers, etc.)
├── README.md                 # Tài liệu hướng dẫn sử dụng repo
└── .gitignore
```

## Cài đặt thư viện

Trên máy không có GPU NVIDIA, chạy script sau để cài bản PyTorch CPU và các thư viện còn lại:

```bash
chmod +x install_cpu.sh
./install_cpu.sh
```

Nếu máy có GPU, chỉ cần chạy

```bash
pip install -r requirements.txt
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
python -m scripts.build_tokenizers --en-path data/raw/IWSLT/train/train.en.txt --vi-path data/raw/IWSLT/train/train.vi.txt --min-freq 2
```

Khi dữ liệu đã chuẩn hóa của Vũ sẵn sàng, thay hai đường dẫn trên bằng file
Anh/Việt thuộc **train** trong `data/processed/`; không lấy dev/test để fit.
Đường dẫn cụ thể theo cấu trúc Vũ bàn giao. Không ghi đè mapping dùng với
checkpoint cũ bằng vocabulary xây lại, vì các hàng embedding phụ thuộc ID.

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
python -m scripts.export_tokenizer encode --tokenizer artifacts/tokenizers/source.json --input data/raw/IWSLT/dev/dev.en.txt --output artifacts/outputs/dev.en.encoded.jsonl
python -m scripts.export_tokenizer decode --tokenizer artifacts/tokenizers/source.json --input artifacts/outputs/dev.en.encoded.jsonl --output artifacts/outputs/dev.en.decoded.jsonl
python -m scripts.export_tokenizer encode --tokenizer artifacts/tokenizers/target.json --input data/raw/IWSLT/dev/dev.vi.txt --output artifacts/outputs/dev.vi.encoded.jsonl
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
    source_path="data/raw/IWSLT/train/train.en.txt",
    target_path="data/raw/IWSLT/train/train.vi.txt",
    source_tokenizer=source_tokenizer,
    target_tokenizer=target_tokenizer,
    batch_size=64,
    shuffle=True,
    seed=42,
)

validation_loader = create_dataloader(
    source_path="data/raw/IWSLT/dev/dev.en.txt",
    target_path="data/raw/IWSLT/dev/dev.vi.txt",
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

Với test, dùng `data/raw/IWSLT/test/test.en.txt` và `test.vi.txt`, giữ
`shuffle=False`. Mặc định giữ batch cuối dù ít mẫu hơn `batch_size`.

Mỗi file chứa một câu trên một dòng, mã hóa UTF-8 (có thể có BOM). Hai file phải
có cùng số dòng; nếu lệch, reader báo lỗi kèm dòng đầu tiên không khớp. Nếu một
phía trống, bỏ cả cặp để giữ alignment. Không tự giải mã HTML entity, lowercase,
lọc câu dài, loại trùng hoặc chia lại tập: các bước chuẩn hóa đó thuộc pipeline
tiền xử lý chung của nhóm.

Để xem thống kê số cặp bị loại:

```python
from src.data import ParallelTextReader

reader = ParallelTextReader("data/raw/IWSLT/train/train.en.txt", "data/raw/IWSLT/train/train.vi.txt")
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
python -m scripts.build_tokenizers --en-path data/raw/IWSLT/train/train.en.txt --vi-path data/raw/IWSLT/train/train.vi.txt
python -m scripts.preview_data --batch-size 4
python -m scripts.preview_data --batch-size 4 --return-tokens
python -m unittest discover -s tests -v
```

Script preview load hai JSON tokenizer thật, không dùng adapter vocabulary cũ
và không tự fit lại. Chọn vị trí JSON bằng `--tokenizer-dir`. Mặc định preview
train raw hiện có; để xem dữ liệu khác, truyền cả `--source-path` và
`--target-path`. Preview in thống kê, batch, encode/decode và thử embedding.
Việc chạy thử bằng train raw xác nhận pipeline kỹ thuật; vocab huấn luyện cuối
cùng cần xây từ train đã được Vũ chuẩn hóa.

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
Hiện dùng greedy, chưa có beam search hoặc scheduled sampling.

### Huấn luyện chính thức

Chuẩn bị dữ liệu đã chuẩn hóa đúng cấu trúc:

```text
data/processed/
├── train/train.en.txt, train.vi.txt
├── dev/dev.en.txt, dev.vi.txt
└── test/test.en.txt, test.vi.txt
```

Để chuẩn hóa riêng IWSLT15, chạy `python -m src.preprocessing.normalize_data
--corpus IWSLT` từ thư mục gốc. Lệnh tạo trực tiếp ba thư mục split ở trên.
Nếu đã có dữ liệu ở đường dẫn đích, dùng `--output-dir` để tạo ở thư mục mới.
Với nhiều corpus, nhóm cần thống nhất và gộp dữ liệu theo từng split ở bước
tiền xử lý. LSTM đọc ba split từ thư mục chỉ định bằng `--data-dir`.
Nếu huấn luyện bằng PhoMT và đánh giá trên IWSLT15, cần loại các cặp PhoMT
trùng với dev/test IWSLT15 trước khi chọn tập con train và xây tokenizer.
ZIP release `0.0.1` có 1.122 cặp trùng với dev và 823 cặp trùng với test
khi đối chiếu cả hai vế sau chuẩn hóa.

```bash
python -m scripts.build_tokenizers --en-path data/processed/train/train.en.txt --vi-path data/processed/train/train.vi.txt
python -m scripts.train_lstm --data-dir data/processed --tokenizer-dir artifacts/tokenizers --run-dir artifacts/lstm
```

Thiết lập trong `configs/lstm_config.yaml`: embedding/hidden 256, một tầng,
dropout 0.1, AdamW lr=0.001, batch 32, 10 epoch. Đây là cấu hình khởi đầu,
chưa được tinh chỉnh cho chất lượng dịch. Có thể override bằng CLI; dùng
`python -m scripts.train_lstm --help` để xem. Script mặc định một CPU thread;
chọn `--threads`, `--device cpu/cuda/auto` theo môi trường.

Lần chạy baseline IWSLT15 dùng 133.166 cặp train, 1.553 cặp dev và 1.268 cặp
test. Xây tokenizer từ train đã chuẩn hóa như lệnh trên, rồi chạy:

```bash
python -m scripts.train_lstm --data-dir data/processed --tokenizer-dir artifacts/tokenizers --run-dir artifacts/lstm-iwslt-baseline --device cpu --threads 2 --epochs 1 --batch-size 8 --embedding-dim 128 --hidden-dim 128 --max-decode-length 40 --tensorboard
```

Checkpoint baseline với seed 42 và giới hạn 40 token cho dev BLEU `0.11499`
và test BLEU `0.12434` khi chấm lại bằng câu tham chiếu gốc. File kết quả
lịch sử ghi `0.11656` và `0.12567` theo cách cũ, dùng tham chiếu decode từ ID.

Output trong run-dir (gitignore):

- `run_config.json`: cấu hình thực tế, đường dẫn và số mẫu sử dụng.
- `history.jsonl`: train loss, dev loss, dev BLEU và thời gian train/dev từng epoch.
- `best.pt`: checkpoint có dev loss thấp nhất; `last.pt`: epoch cuối.
- `results.json`: loss/BLEU test của best checkpoint, chỉ đánh giá sau chọn model.
- `tensorboard/`: file `events.out.tfevents...` khi có `--tensorboard`. Giữ thư mục
  này để chia sẻ log với giảng viên. Mở bằng `tensorboard --logdir <run-dir>/tensorboard`.

BLEU dùng các token tham chiếu gốc từ loader (`return_tokens=True`), trước khi
ánh xạ từ ngoài vocabulary thành `<unk>`. JSON lưu thang **0–1** và
`bleu_reference: "original_target_tokens"`; TensorBoard hiển thị BLEU trên
thang **0–100**. So sánh các lượt chạy với cùng dữ liệu tham chiếu và cách tính.
Checkpoint đóng gói vocabulary nên dịch không phụ thuộc JSON tokenizer nằm
ngoài. `--resume` khôi phục model, hai vocabulary và trạng thái AdamW từ
checkpoint cuối epoch. Chỉ định một thư mục kết quả mới để giữ lịch sử cũ.

Ví dụ tiếp tục từ `last.pt` ở cuối epoch 1, chạy thêm epoch 2 và 3:

```bash
python -m scripts.train_lstm --resume artifacts/lstm-iwslt-full-1ep-20261130/last.pt --data-dir data/processed --run-dir artifacts/lstm-iwslt-resume --epochs 3 --batch-size 8 --max-decode-length 60 --select-by dev_bleu --log-every 250 --device auto --tensorboard
```

`--epochs` là số thứ tự epoch cuối cùng. Khi resume, script chấm checkpoint
đầu vào trên dev với cùng thiết lập giải mã, ghi thành dòng `resume_baseline`,
rồi so với các epoch mới. `--select-by dev_bleu` chọn BLEU dev cao nhất và dùng
dev loss để xử lý trường hợp bằng điểm. Checkpoint hiện nằm ở cuối epoch.

### Chạy kiểm tra nhanh bằng dữ liệu raw có sẵn

Lệnh này chỉ thử pipeline trên một tập nhỏ, không phải kết quả thí nghiệm cuối:

```bash
python -m scripts.build_tokenizers --en-path data/raw/IWSLT/train/train.en.txt --vi-path data/raw/IWSLT/train/train.vi.txt
python -m scripts.train_lstm --data-dir data/raw/IWSLT --run-dir artifacts/lstm-smoke --epochs 1 --batch-size 4 --embedding-dim 16 --hidden-dim 32 --max-decode-length 12 --train-limit 16 --eval-limit 8
python -m scripts.translate_lstm --checkpoint artifacts/lstm-smoke/best.pt --sentence "I love learning ." --max-len 12 --attention-output artifacts/lstm-smoke/attention.png
```

`results.json` đánh dấu `limited_run=true` khi dùng giới hạn mẫu. CLI dịch
chuẩn hóa câu mới bằng `normalize_english_text` giống preprocessing của nhóm;
run bằng raw ở ví dụ chỉ xác nhận kỹ thuật. Dùng dữ liệu chuẩn hóa nhất quán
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

### Notebook huấn luyện trên Kaggle

Danh sách các notebook train chính, Input cần gắn và thứ tự chạy IWSLT15/PhoMT
được ghi tại [notebooks/README.md](notebooks/README.md). Thư mục giữ bốn notebook
train chính; các bản pilot, benchmark và resume trùng chức năng có thể tìm lại
trong lịch sử Git.

### Huấn luyện gần 3 triệu cặp PhoMT qua nhiều phiên Kaggle

Import `notebooks/train_phomt_full.ipynb` và gắn dataset `nmt-phomt`. Notebook
dùng cấu hình của pilot 50.000 cặp: bỏ cặp train trùng dev/test PhoMT sau chuẩn
hóa và cặp có một phía quá 100 token, giữ nguyên dev/test sau chuẩn hóa. Kết
quả là 2.970.370 cặp train. Vocab được xây trên toàn bộ tập train đó.

Phiên đầu dùng `SESSION = "start"`. Ở mỗi phiên sau, dùng `SESSION = "continue"`
và gắn Output của đúng một phiên đã *Successful* gần nhất. Các file `last.pt`
và `progress.json` chứa checkpoint và số batch đã hoàn thành. Script kiểm tra
hash dữ liệu, seed, batch size và thứ tự xáo trộn trước khi tiếp tục. Phiên train
dừng sau khoảng 8 giờ huấn luyện, lưu checkpoint mỗi 2.500 batch và khi kết thúc
phiên. Khi đủ cả epoch, mở một phiên `continue` cuối để chấm toàn bộ dev/test PhoMT.
