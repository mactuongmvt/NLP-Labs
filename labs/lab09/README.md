# Lab 09 — Named Entity Recognition and Information Extraction

Lab này xây dựng baseline và fine-tune ALBERT cho NER trên toàn bộ CoNLL-2003, xử lý BIO/subword alignment, đánh giá entity-level và trích xuất thông tin từ văn bản.

## Thông tin

- Họ và tên: Mạc Văn Tường
- Mã sinh viên: 23001951
- Lớp học phần: MAT3561E 4

## Cấu trúc

- `calculations.md`: bài BIO, entity boundary và tensor shapes
- `prediction.md`: ba prediction trước thí nghiệm
- [`calculations.pdf`](calculations.pdf): bản viết tay các bài tính
- [`prediction.pdf`](prediction.pdf): bản viết tay prediction
- `baseline_ner.py`: dữ liệu, token features, Logistic Regression và entity metrics
- `tokenizer_alignment.ipynb`: Strategy A, ignore index và phân tích tokenization trên 30 câu
- `ner_finetuning.ipynb`: huấn luyện, các thí nghiệm, ứng dụng IE và Learning Check
- `results.csv`: kết quả token-level, entity-level và IE
- `entity_metrics.csv`: precision, recall, F1 riêng cho PER, ORG, LOC, MISC
- `entity_length_analysis.png`: F1 theo độ dài entity
- `confusion_matrix.png`: word-level BIO confusion matrix
- `error_analysis.md`: 5 FP, 5 FN và 5 boundary errors
- `information_extraction.py`: alignment, ALBERT token classifier, training và raw-text IE
- `reflection.md`: reflection 300–500 từ

## Dữ liệu và model

Dùng toàn bộ [CoNLL-2003](https://huggingface.co/datasets/eriktks/conll2003): 14.041 câu train, 3.250 validation và 3.453 test. Giữ các split gốc, không chia lại 6/2/2. Bản Hugging Face dùng IOB2/BIO; không dùng POS/chunk annotations làm features.

Tải các file Parquet tại revision `e8237f8875e4ecf7f60b07ae49691b85cf893410`, lưu trong `models/datasets/lab09`. Không chạy remote dataset-loading script. Các file gốc có SHA256 được in trong notebook. Dữ liệu Reuters có điều kiện sử dụng riêng được ghi ở dataset card; repository cung cấp code tải thay vì đưa lại toàn bộ corpus lên Git.

Model là [`albert/albert-base-v2`](https://huggingface.co/albert/albert-base-v2), revision `8e2f239c5f8a2c0f253781ca60135db913e5c80c`, dùng lại cache từ Lab 08. Khởi tạo từ pretrained backbone gốc và head 9 nhãn mới, không dùng checkpoint sentiment. Tokenizer ALBERT chuẩn hóa chữ thường nên mất tín hiệu viết hoa; baseline vẫn có features chữ hoa.

## Cấu hình và đánh giá

- Baseline: token features và từ lân cận, Logistic Regression, `C=1`, SAGA, `max_iter=300`, seed 42.
- ALBERT: fine-tune toàn bộ, 3 epochs, batch size 16, AdamW, learning rate `2e-5`, weight decay 0.01, warmup 10%, gradient clipping 1.0, seed 42.
- Max length 128 tính cả special tokens; dynamic padding và gom batch có độ dài gần nhau. Câu dài chia tại ranh giới word rồi ghép prediction về câu đầy đủ; không bỏ word ở cuối câu. Context giữa các chunk không được trao đổi.
- Strategy A: subword đầu tiên nhận label; các subword tiếp theo, special token và padding dùng `-100`.
- Chọn checkpoint bằng validation entity-level F1. Cả hai model đánh giá cùng toàn bộ test set.
- Entity đúng phải khớp loại và cả hai ranh giới word. Dùng quy ước CoNLL/seqeval cho I-tag không hợp lệ; không sửa prediction theo gold. Token F1 là micro trên 8 BIO nhãn entity, không tính `O`.
- Entity length tính theo word gốc. Rare entity analysis đếm surface form và type khớp chính xác trong train, có phân biệt chữ hoa.
- IE chọn Option A — News: 30 câu news-style tự soạn có gold spans, đánh giá PER/ORG/LOC. Tập nhỏ này không đại diện đầy đủ cho tin tức thực tế.

## Cách chạy

Từ thư mục gốc repository:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

Chạy `tokenizer_alignment.ipynb`, sau đó `ner_finetuning.ipynb`. Có thể chạy notebook từ thư mục gốc hoặc `labs/lab09`. Lần đầu cần Internet để tải dữ liệu/model; các lần sau dùng cache. Máy CPU có thể cần nhiều thời gian vì chạy toàn bộ corpus.

Checkpoint lưu tại `checkpoints/lab09`, được Git bỏ qua. `REUSE_CHECKPOINTS = True` dùng lại kết quả hoàn tất hoặc tiếp tục từ checkpoint mỗi 100 batches; thời gian hiển thị là thời gian training gốc, gồm validation. Đặt `False` để train lại. Test inference, download và chuẩn bị features không tính trong training time.

Sau khi train, thử raw-text IE từ thư mục gốc:

```powershell
python labs/lab09/information_extraction.py "Barack Obama visited Paris."
```

Tham khảo cách alignment và token classification tại [Hugging Face](https://huggingface.co/docs/transformers/tasks/token_classification). Không cần `pipeline("ner")` để chạy phần core.

## AI assistance statement

- Hỗ trợ kiểm tra code, debugging, chỉnh một số phần trình bày và giải thích lỗi trong quá trình làm lab.
- Một phần code hỗ trợ thí nghiệm, kiểm tra implementation và một số nội dung trình bày.
- Chạy lại notebook, kiểm tra các phép tính cơ bản và đối chiếu kết quả với `results.csv`.
