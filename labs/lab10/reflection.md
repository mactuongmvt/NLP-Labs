# Reflection

Lab 08, Lab 09 và Lab 10 đều dùng pretrained Transformer để tạo representation có context, nhưng mục tiêu dự đoán khác nhau. Backbone không tự quyết định bài toán là sentiment, NER hay QA. Cách chọn hidden states, prediction head, target và loss quyết định đầu ra mà model cần học.

```text
                    Pretrained Transformer
                      /        |        \
                 [CLS]     Token reps   Token reps
                   |           |            |
            Classification    NER       Start / End
                   |           |            |
                Lab 08      Lab 09       Lab 10
```

Ở Lab 08, mỗi review có một nhãn sentiment. Model lấy representation từ vị trí `[CLS]` rồi đưa qua classification head để tạo logits cho các lớp. Dù chỉ có một label cuối cùng, những token khác vẫn tham gia cung cấp thông tin cho representation của cả review.

Ở Lab 09, cần nhận diện entity tại từng vị trí. Hidden state của mỗi token được đưa qua cùng một linear head để dự đoán nhãn BIO. Target là một dãy labels, thay vì một label cho cả câu. Vì annotation gắn với word nhưng tokenizer tạo subword, cần alignment và bỏ các target không dùng khỏi loss.

Lab 10 nhận cả question và context. Hidden states phải thể hiện thông tin liên quan giữa hai phần này. QA head tạo một dãy start logits và một dãy end logits; target là hai token positions. Hai đầu kết hợp để xác định một answer span có độ dài thay đổi. Model không sinh ra câu trả lời mới mà lấy đoạn văn bản từ context gốc.

Điểm khó riêng của QA là chuyển character offsets sang token indices rồi chuyển prediction trở lại text. Special tokens, subword và windows đều làm hai hệ vị trí khác nhau. Một window không chứa đáp án cũng không có nghĩa toàn bộ question không có đáp án. Khi context dài, cần xem các windows trước khi chọn span cuối cùng.

Cách đánh giá cũng thay đổi theo nhiệm vụ. Sentiment thường dùng classification metrics; NER cần kiểm tra cả loại lẫn ranh giới entity; QA dùng EM và word-overlap F1. Một prediction thiếu vài từ có thể mất EM nhưng vẫn còn F1. Vì vậy không thể chỉ dùng một kiểu accuracy cho cả ba lab.

Qua chuỗi bài này, phần có thể dùng lại là backbone biểu diễn ngôn ngữ. Thay head vẫn cần target đúng và fine-tuning phù hợp, không làm model tự biết mọi nhiệm vụ. Extractive QA còn giả định context đã được cung cấp; khi chưa biết tài liệu nào chứa đáp án thì cần thêm retrieval, là bước tiếp theo để tìm hiểu RAG.
