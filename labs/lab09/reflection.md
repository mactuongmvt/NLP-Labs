# Reflection

Cùng một pretrained Transformer có thể dùng cho sequence classification và token classification vì phần backbone tạo ra hidden state cho từng token. Những vector này chứa thông tin của token cùng context xung quanh. Backbone chưa quyết định đầu ra phải là một nhãn cho cả câu hay nhiều nhãn cho từng vị trí; cách sử dụng hidden states và prediction head mới quyết định điều đó.

Ở Lab 08, một review nhận một nhãn sentiment. Model lấy representation từ vị trí `[CLS]`, qua classification head để tạo logits Positive và Negative. Các token còn lại vẫn góp thông tin thông qua các layer Transformer, dù không nhận nhãn sentiment riêng.

Ở Lab 09, model giữ hidden state tại từng vị trí và đưa qua linear head có 9 đầu ra tương ứng các nhãn BIO. Vì vậy, cùng một câu có thể chứa tên người, tổ chức, địa điểm và những từ nằm ngoài entity. Head được dùng chung cho các vị trí, nhưng mỗi hidden state khác nhau nên prediction có thể khác nhau.

Thay head không có nghĩa model tự biết NER ngay. Head mới cần được học từ token labels, đồng thời backbone được fine-tune theo bài toán. Dataset gán nhãn theo word nhưng tokenizer tạo subword, nên alignment là phần cần xử lý riêng. Bài này chỉ gán target cho subword đầu tiên; các vị trí còn lại dùng `-100`. Những token bị bỏ target vẫn có mặt trong quá trình tính representation.

NER cũng cần cách đánh giá khác sentiment classification. Dự đoán đúng một phần tên chưa đủ để nhận diện đúng entity. Ví dụ, tìm được `New` nhưng bỏ `York` vẫn sai ở entity level. Vì vậy cần kiểm tra cả loại lẫn ranh giới thay vì chỉ nhìn token accuracy, nhất là khi nhãn `O` xuất hiện nhiều.

Điểm chung giữa hai lab là dùng lại phần biểu diễn ngôn ngữ đã học, sau đó điều chỉnh đầu ra và loss theo nhiệm vụ. Context hữu ích khi cùng một tên mang vai trò khác nhau giữa các câu, nhưng không đảm bảo mọi entity hiếm hoặc dài đều được dự đoán đúng. Việc ghép các BIO spans thành dictionary cho thấy token classification có thể trở thành một bước trong hệ thống trích xuất thông tin, còn suy ra quan hệ giữa các entity vẫn là bài toán tiếp theo.
