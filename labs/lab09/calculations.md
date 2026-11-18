# Calculations

## 6. Bài 1 — BIO

Câu: `Elon Musk founded SpaceX in California.`

| Token | Label |
| --- | --- |
| Elon | B-PER |
| Musk | I-PER |
| founded | O |
| SpaceX | B-ORG |
| in | O |
| California | B-LOC |
| . | O |

`Elon` bắt đầu tên người, `Musk` tiếp tục cùng entity. `SpaceX` và `California` bắt đầu hai entity khác. Các token còn lại nằm ngoài entity.

## 7. Bài 2 — Entity boundary

| Token | Label |
| --- | --- |
| University | B-ORG |
| of | I-ORG |
| California | I-ORG |
| Berkeley | I-ORG |

Theo giả thiết, toàn bộ cụm là một organization. Nếu chỉ ghi `ORG` ở mọi token thì biết được loại nhưng không biểu diễn rõ token bắt đầu entity mới. BIO giúp phân biệt một cụm organization dài với các organization đứng cạnh nhau.

## 15. Bài 3 — Shape

Cho batch size $B=8$, sequence length $T=128$, hidden dimension $d=768$ và số nhãn $C=9$.

Mỗi token có một vector 768 chiều:

$$H\in\mathbb{R}^{8\times128\times768}.$$

Linear head dùng $W\in\mathbb{R}^{768\times9}$ và $b\in\mathbb{R}^{9}$:

$$Z=HW+b\in\mathbb{R}^{8\times128\times9}.$$

Mỗi token có một label ID nên:

$$Y\in\mathbb{Z}^{8\times128}.$$

Labels ở special token, padding và subword được bỏ qua dùng giá trị `-100`; đây không phải một lớp thứ mười.
