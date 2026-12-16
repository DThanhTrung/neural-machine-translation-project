# Notebook LSTM dùng trên Kaggle

## Các notebook huấn luyện chính

| Notebook | Mục đích | Input cần gắn trên Kaggle |
| --- | --- | --- |
| [train_iwslt15_bundle.ipynb](train_iwslt15_bundle.ipynb) | Tiếp tục từ checkpoint epoch 1, train IWSLT15 đến hết epoch 3 | Dataset chứa `iwslt15-resume-bundle.zip`, gồm dữ liệu đã chuẩn hóa và checkpoint epoch 1 |
| [train_iwslt15_epoch4_5.ipynb](train_iwslt15_epoch4_5.ipynb) | Tiếp tục từ checkpoint epoch 3, train IWSLT15 đến hết epoch 5 | Dataset `iwslt15continue` và Notebook Output của `iwslt15train` Version 1 |
| [train_phomt_full.ipynb](train_phomt_full.ipynb) | Train một epoch trên 2.970.370 cặp PhoMT sau lọc, chia qua nhiều phiên Kaggle | Dataset `nmt-phomt`; từ phiên thứ hai cần thêm Output của phiên trước đã Successful |
| [train_phomt_lstm_1m.ipynb](train_phomt_lstm_1m.ipynb) | Train từ đầu trên 1 triệu cặp PhoMT, gồm 31 mini epoch, mỗi mini epoch 1.024 batch × 32 cặp | Dataset `nmt-phomt` |

Lượt IWSLT15 epoch 1 được chạy bằng `scripts/train_lstm.py` trên máy; hai notebook IWSLT15 ở trên tiếp tục từ checkpoint, không khởi tạo lại mô hình.

Với PhoMT toàn bộ, phiên đầu đặt `SESSION = "start"`. Các phiên tiếp theo đặt `SESSION = "continue"`, đính kèm Output của phiên Successful gần nhất và giữ nguyên cấu hình. Notebook dùng `last.pt` và `progress.json` để tiếp tục đúng vị trí. Làm theo phần hướng dẫn đầu notebook để chạy phiên đánh giá sau khi hoàn thành epoch.

Với PhoMT 1 triệu cặp, một mini epoch tương ứng 32.768 lượt cặp câu. Sau 31 mini epoch, mô hình đã sử dụng cả 1 triệu dòng trong pool và lặp lại 15.808 dòng đầu; đây không phải 31 lượt đi hết toàn bộ pool.

## Cách dùng

1. Import notebook cần chạy vào Kaggle.
2. Gắn đúng Input ghi trong bảng và hướng dẫn đầu notebook.
3. Chọn GPU trong Session options, kiểm tra cấu hình ở cell đầu.
4. Chọn Save Version → Save & Run All.
5. Sau khi phiên Successful, tải hoặc lưu Notebook Output chứa checkpoint và các file kết quả. Khi train tiếp, dùng Output đó làm Input cho phiên sau.

Các file `.ipynb` trong thư mục này là notebook nguồn, không kèm toàn bộ output của các phiên Kaggle đã chạy. Việc có notebook nguồn trên GitHub không thay thế việc lưu checkpoint, tokenizer và log kết quả từ Kaggle.

## Các notebook hỗ trợ

- Test dịch với checkpoint đã train: [demo_lstm_iwslt_phomt.ipynb](demo_lstm_iwslt_phomt.ipynb) và [demo_lstm_iwslt_phomt_beam.ipynb](demo_lstm_iwslt_phomt_beam.ipynb).
- Đánh giá cấu hình giải mã PhoMT: [evaluate_phomt_decode_lengths.ipynb](evaluate_phomt_decode_lengths.ipynb) và [evaluate_phomt_beam_search.ipynb](evaluate_phomt_beam_search.ipynb).
- Vẽ attention của bản dịch bằng beam search: [visualize_lstm_beam_attention.ipynb](visualize_lstm_beam_attention.ipynb).

Các notebook pilot, benchmark và biến thể resume trùng chức năng đã được lược khỏi thư mục hiện tại. Có thể tìm lại trong lịch sử Git trước commit dọn notebook; các script Python tương ứng vẫn được giữ trong `scripts/`.
