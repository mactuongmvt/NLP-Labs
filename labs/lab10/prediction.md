# Prediction trước thí nghiệm

## Prediction 1 — Lexical overlap

**Prediction:** Model có thể nhầm khi nhiều vị trí cùng chứa các từ giống question nhưng chỉ một vị trí trả lời đúng.

**Reason:** Từ giống nhau là một dấu hiệu, nhưng chưa đủ để xác định đúng quan hệ mà câu hỏi cần. Các đoạn chứa từ khóa giống nhau có thể nói về những đối tượng hoặc sự kiện khác nhau.

**Confidence:** Trung bình.

**Expected evidence:** So sánh nhóm question/context có overlap cao và thấp, đồng thời xem các prediction chọn nhầm đoạn chứa từ khóa.

## Prediction 2 — Answer length

**Prediction:** Answer span dài thường khó xác định đầy đủ ranh giới hơn span ngắn.

**Reason:** Model cần lấy đúng cả phần bắt đầu và phần kết thúc. Với câu trả lời dài, việc thiếu hoặc thêm một cụm từ dễ làm mất Exact Match, dù một phần đáp án vẫn đúng.

**Confidence:** Trung bình.

**Expected evidence:** So sánh EM và F1 của các nhóm 1, 2–3, 4–6 và 7+ token; xem riêng lỗi wrong start và wrong end.

## Prediction 3 — Irrelevant information

**Prediction:** Thêm nhiều thông tin không liên quan hoặc distractor có thể làm performance giảm.

**Reason:** Model có nhiều đoạn để lựa chọn hơn. Một đoạn không trả lời câu hỏi vẫn có thể chứa những từ hoặc tên gần giống với thông tin cần tìm.

**Confidence:** Trung bình.

**Expected evidence:** Giữ question và đáp án, thêm phần context không liên quan rồi so sánh EM/F1 và các span được chọn.

## Prediction 4 — Sentence order

**Prediction:** Đổi thứ tự một số câu có thể làm prediction thay đổi dù đáp án vẫn còn trong context.

**Reason:** Vị trí của thông tin và các câu xung quanh đều thay đổi. Model có thể dựa vào những yếu tố này khi chọn answer span, nên không nhất thiết giữ nguyên prediction.

**Confidence:** Trung bình.

**Expected evidence:** So sánh prediction trước và sau khi đổi thứ tự; cập nhật character offset của gold answer để không chấm sai chỉ vì đáp án đã chuyển vị trí.
