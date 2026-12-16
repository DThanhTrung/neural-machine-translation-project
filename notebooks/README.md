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

## Các notebook dịch, đánh giá và trực quan hóa chính

| Notebook | Dùng khi nào | Input cần gắn trên Kaggle |
| --- | --- | --- |
| [demo_lstm_iwslt_phomt_beam.ipynb](demo_lstm_iwslt_phomt_beam.ipynb) | Nhập câu tiếng Anh, dịch bằng IWSLT15/PhoMT và so sánh greedy với Beam 5 | Output của `iwsslt15trainlan3` có `best.pt` và/hoặc `trainphomtpart5` có `last.pt` |
| [visualize_lstm_beam_attention.ipynb](visualize_lstm_beam_attention.ipynb) | Dịch ba câu mẫu bằng PhoMT, tách dấu câu cuối, dùng Beam 5 và chặn lặp cụm hai token; xuất attention PNG | Output của `trainphomtpart5` có `last.pt` |
| [evaluate_phomt_decode_lengths.ipynb](evaluate_phomt_decode_lengths.ipynb) | So sánh giới hạn giải mã 60/100 token trên dev PhoMT rồi chấm test với cấu hình đã chọn | Dataset `nmt-phomt` và Output của `trainphomtpart5` có `last.pt`, `progress.json` |
| [evaluate_phomt_beam_search.ipynb](evaluate_phomt_beam_search.ipynb) | So sánh greedy, beam 3 và beam 5 cho checkpoint PhoMT 1 triệu cặp | Dataset `nmt-phomt` và Output của `train1trieucapphomt` có `last.pt` |
| [plot_iwslt15_training_history.ipynb](plot_iwslt15_training_history.ipynb) | Đọc các mốc lịch sử IWSLT15 và vẽ train loss, val loss, val BLEU | Làm theo nguồn dữ liệu và lựa chọn biểu đồ ghi ở đầu notebook |

Để **test câu mới**, mở `demo_lstm_iwslt_phomt_beam.ipynb`, chạy các cell nạp checkpoint một lần, sau đó sửa danh sách `sentences` ở cell cuối và chạy lại cell đó. Notebook dịch và attention dùng checkpoint đã train, không huấn luyện lại mô hình. Có thể chọn CPU khi chỉ thử vài câu.

Với notebook attention Beam 5, ảnh nằm trong `/kaggle/working/beam_attention`. Chỉnh danh sách câu ở cell cuối để dịch và vẽ các câu khác.

Các bản thử giải mã khác vẫn được giữ để đối chiếu: [demo_lstm_iwslt_phomt.ipynb](demo_lstm_iwslt_phomt.ipynb) (greedy), [demo_lstm_top_p_sampling.ipynb](demo_lstm_top_p_sampling.ipynb) (sampling) và [visualize_lstm_cross_attention.ipynb](visualize_lstm_cross_attention.ipynb) (attention của greedy). Khi cần demo với beam search, dùng hai notebook đầu bảng.

Các notebook pilot, benchmark và biến thể resume trùng chức năng đã được lược khỏi thư mục hiện tại. Có thể tìm lại trong lịch sử Git trước commit dọn notebook; các script Python tương ứng vẫn được giữ trong `scripts/`.
