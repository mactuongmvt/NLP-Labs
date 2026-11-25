# Lab 10 — Extractive Question Answering

Lab này dùng SQuAD 1.1 để xây dựng baseline lexical overlap và fine-tune ALBERT với start/end head. Các thí nghiệm gồm context length, EM/F1, lexical overlap, answer length, thông tin thừa và thứ tự câu.

## Thông tin

- Họ và tên: Mạc Văn Tường
- Mã sinh viên: 23001951
- Lớp học phần: MAT3561E 4

## Cấu trúc

- `calculations.md`: start/end, loss, character spans và bài tính F1
- `prediction.md`: bốn prediction trước thí nghiệm
- [`calculations&prediction.pdf`](calculations%26prediction.pdf): bản viết tay các bài tính và prediction
- `tokenizer_alignment.ipynb`: question/context tokenization, offsets và sliding windows
- `qa_model.py`: dữ liệu, baseline, alignment, ALBERT, training và decoding
- `qa_finetuning.ipynb`: các thí nghiệm, kết quả và Learning Check
- `results.csv`: EM, F1, validation scores, cấu hình và training time
- `learning_curves.png`: training/validation loss và validation EM/F1
- `em_f1_analysis.png`: so sánh EM/F1
- `answer_length_analysis.png`: F1 theo độ dài gold answer
- `error_analysis.md`: 5 wrong start, 5 wrong end và 5 wrong span
- `document_qa.py`: hỏi đáp trên context hoặc file văn bản được cung cấp
- `reflection.md`: tổng kết 300–500 từ

## Model và dữ liệu

Model/tokenizer: [`albert/albert-base-v2`](https://huggingface.co/albert/albert-base-v2), revision `8e2f239c5f8a2c0f253781ca60135db913e5c80c`. Dùng pretrained backbone gốc như Lab 08–09 với QA head mới; không dùng weights đã fine-tune sentiment/NER hoặc checkpoint QA đã huấn luyện sẵn.

[SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) có 87.599 câu hỏi train và 10.570 dev công khai. Bài này dùng tập con cố định 1.000 train / 200 validation / 200 test để chạy trên CPU. Train lấy từ official train; official dev được chia thành hai nhóm bài viết không giao nhau để lấy validation và test nội bộ. Không gọi tập test này là test ẩn chính thức của SQuAD. Seed 42; các ID và SHA256 dữ liệu được lưu trong metadata checkpoint.

Code tự tải JSON gốc về `models/datasets/lab10`; model cache ở `models/huggingface`. Các thư mục cache được Git bỏ qua. Mọi gold character offsets được đối chiếu với context gốc; không sửa gold dựa trên prediction.

## Cấu hình và đánh giá

- Baseline chọn câu bằng keyword overlap và xét spans tối đa 6 word tokens theo regex; giới hạn này ảnh hưởng kết quả của nhóm đáp án dài.
- Ba lần fine-tune độc lập: max length 128, 256, 384; cùng dữ liệu và seed.
- Batch size 4, 2 epochs, AdamW, learning rate `3e-5`, weight decay 0.01, warmup 10%, gradient clipping 1.0.
- Stride 32 cố định để hợp lệ ở cả ba độ dài; question tối đa 64 subword tokens. Notebook có minh họa riêng cấu hình 384/stride 128 trong đề.
- Dynamic padding, gom batch gần độ dài; không cắt bỏ phần context phía sau mà dùng sliding windows. Context length thay đổi số windows/bước training.
- Loss dùng reference đầu tiên. Window không chứa trọn đáp án dùng CLS làm target; question gốc vẫn answerable.
- Start/end decoding chỉ xét context tokens, `start <= end`, tối đa 64 subword tokens/span, xét 20 start và 20 end candidates mỗi window. Đáp án được cắt từ context gốc bằng offsets.
- Mỗi cấu hình giữ epoch có validation F1 cao nhất, giữ epoch trước nếu bằng điểm. Chọn độ dài bằng validation F1; tie-break bằng validation EM rồi ưu tiên độ dài nhỏ hơn. Test chỉ dùng báo cáo.
- EM/F1 theo [SQuAD 1.1 evaluator](https://github.com/huggingface/evaluate/blob/main/metrics/squad/compute_score.py): lowercase, bỏ ASCII punctuation/English articles, chuẩn hóa khoảng trắng; F1 dùng multiset words. Lấy max qua các references cho từng metric. Kết quả báo theo thang **0–100**.
- Answer length tính bằng whitespace words của reference đầu tiên. Wrong start/end dùng raw character offsets, khác normalization của EM.
- Training time gồm training, validation và lưu checkpoint; không gồm download, preprocessing hoặc test inference. Hardware và histories nằm trong notebook.

## Cách chạy

Từ thư mục gốc repository:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

Chạy `tokenizer_alignment.ipynb`, sau đó `qa_finetuning.ipynb`, từ repository root hoặc `labs/lab10`. Dùng môi trường chung đã có ở các lab trước, không cần thêm dependency.

Checkpoint ở `checkpoints/lab10/{128,256,384}`. `REUSE_CHECKPOINTS = True` dùng lại run hoàn tất hoặc tiếp tục từ checkpoint mỗi 50 batches. Training time được giữ từ lần chạy gốc. Đặt `False` để train lại; clone mới chưa có checkpoint sẽ phải train. Các weights không đưa lên Git.

Sau khi chạy notebook, có thể hỏi với context trực tiếp:

```powershell
python labs/lab10/document_qa.py "What is the capital of France?" --context "The capital of France is Paris."
```

Hoặc dùng `--file path/to/document.txt` để đọc tài liệu UTF-8. Đây là extractive QA với context được đưa sẵn, chưa có retrieval/RAG. Không triển khai phần mở rộng SQuAD 2.0; model chưa có cơ chế từ chối no-answer đáng tin cậy. Logit score không phải xác suất đúng của câu trả lời.

## AI assistance statement

- Hỗ trợ kiểm tra code, debugging, chỉnh một số phần trình bày và giải thích lỗi trong quá trình làm lab.
- Một phần code hỗ trợ thí nghiệm, kiểm tra implementation và một số nội dung trình bày.
- Chạy lại notebook, kiểm tra các phép tính cơ bản và đối chiếu kết quả với `results.csv`.
