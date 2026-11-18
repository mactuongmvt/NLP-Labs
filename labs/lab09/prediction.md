# Prediction trước thí nghiệm

## Prediction 1 — Pretrained Transformer so với baseline

**Prediction:** Pretrained Transformer có thể đạt entity-level F1 cao hơn classifier dùng word features.

**Reason:** Cùng một từ có thể mang loại entity khác nhau tùy câu. Representation có context giúp phân biệt những trường hợp mà đặc điểm riêng của từ chưa đủ rõ.

**Confidence:** Cao.

**Expected evidence:** So sánh precision, recall và F1 của hai model trên cùng test set; xem thêm các trường hợp cùng tên nhưng khác loại entity.

## Prediction 2 — Entity dài

**Prediction:** Entity nhiều token thường khó nhận diện đầy đủ hơn entity một token.

**Reason:** Với `Microsoft`, model chỉ cần xác định một token. Với `United Nations Security Council`, model phải xác định đúng cả loại và hai đầu của cụm. Chỉ cần bỏ sót một token thì entity không còn khớp hoàn toàn.

**Confidence:** Trung bình.

**Expected evidence:** So sánh entity-level performance của các nhóm 1, 2, 3 và 4+ token, đồng thời xem các boundary error.

## Prediction 3 — Entity hiếm

**Prediction:** Entity xuất hiện ít trong training data có thể gây lỗi nhiều hơn.

**Reason:** Model có ít ví dụ để học cách tên đó được sử dụng. Tuy nhiên, context và những phần tên quen thuộc vẫn có thể giúp dự đoán, nên entity hiếm không nhất thiết luôn sai.

**Confidence:** Trung bình.

**Expected evidence:** Đếm số lần mỗi entity trong test xuất hiện ở train, rồi so sánh recall của nhóm chưa thấy, xuất hiện 1–2 lần và từ 3 lần trở lên.
