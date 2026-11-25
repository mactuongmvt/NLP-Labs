# Calculations

## 6. Bài 1 — Start / End

Đánh số token từ 0:

| Index | Token |
| --- | --- |
| 0 | The |
| 1 | capital |
| 2 | of |
| 3 | France |
| 4 | is |
| 5 | Paris |
| 6 | . |

Với answer `Paris`:

$$start=5,\qquad end=5.$$

Với answer `capital of France`:

$$start=1,\qquad end=3.$$

Trong bài này, end token là vị trí **bao gồm** token cuối. Nếu dùng Python slicing trên danh sách token thì lấy `tokens[start:end+1]`.

## 7. Bài 2 — Start loss

Gold start ở token 5, model gán xác suất $0.60$:

$$L_{start}=-\ln P_{start}(5)=-\ln(0.60)\approx0.5108.$$

Tương tự, nếu gold end ở vị trí $j$:

$$L_{end}=-\ln P_{end}(j).$$

Đề không cho phân phối end cụ thể nên không tự đặt thêm giá trị số cho $L_{end}$.

## 8. QA loss

$$L=\frac{L_{start}+L_{end}}{2}.$$

Cần hai prediction vì chỉ biết vị trí bắt đầu thì chưa biết câu trả lời dài đến đâu. Start và end cùng xác định ranh giới của một span có độ dài thay đổi.

## 12. Bài 3 — Character span

Context: `The capital of France is Paris.`

- Ký tự đầu của `Paris`: index **25**.
- Ký tự cuối của `Paris`: index **29**.
- Character span dùng end-exclusive: **[25, 30)**.
- Kiểm tra: `context[25:30] == "Paris"`.
- Trong dãy token minh họa ở Bài 1: start token = end token = **5**.
- Với tokenizer ALBERT cho cặp question `What is the capital of France?` và context trên, token `▁paris` ở vị trí **14** trong toàn bộ input; offset của token là **(25, 30)**. Khi đó start token = end token = **14**.

Character index đếm ký tự trong context gốc. Vị trí trong input của model còn phụ thuộc question, special tokens và cách chia subword; không lấy character index 25 làm token index. Bảng tokenizer thật nằm trong `tokenizer_alignment.ipynb`.

## 19. Bài tính F1

Gold: `Paris France`. Prediction: `France`.

Có 1 token trùng, prediction có 1 token và gold có 2 token:

$$P=\frac{1}{1}=1,\qquad R=\frac{1}{2}=0.5.$$

$$F1=\frac{2PR}{P+R}=\frac{2\times1\times0.5}{1+0.5}=\frac{2}{3}\approx0.6667.$$

Theo thang 0–100, F1 khoảng **66.67**. Exact Match = **0** vì prediction thiếu `Paris` sau normalization.
