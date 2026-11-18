# Error Analysis

Dùng prediction của ALBERT đã chọn bằng validation F1 trên toàn bộ test set. Một entity chỉ đúng khi khớp cả loại và ranh giới word. Các ví dụ dưới đây thuộc 15 câu khác nhau; chỉ số câu bắt đầu từ 0.

Tần suất là số lần surface form và loại entity khớp chính xác trong train, có phân biệt chữ hoa. Với FP, đếm tên/loại mà model dự đoán; với FN và boundary error, đếm gold entity.

## 5 false positives

| Text | Gold | Prediction | Error type | Explanation |
| --- | --- | --- | --- | --- |
| test 25: on Friday for their friendly against Scotland at Murrayfield more than a year after the 30-year-old wing announced he was retiring following differences over selection . | O at predicted span | wing [PER] | false positive | wing đang chỉ vị trí của cầu thủ, không phải tên riêng. Context nói về một người nhưng không phải mọi từ chỉ người đều là PER. Tần suất entity đang xét trong train: 0. |
| test 125: S. Doull c subs ( M. Wasim ) b Waqar 1 | O at predicted span | subs [PER] | false positive | subs nằm trong dòng kết quả xen kẽ nhiều tên người, nhưng gold không coi nó là tên. Model đã đưa thêm từ này vào PER; cách trình bày ngắn có thể làm trường hợp này dễ nhầm. Tần suất entity đang xét trong train: 0. |
| test 298: CRICKET - LARA SUFFERS MORE AUSTRALIAN TOUR MISERY . | O at predicted span | AUSTRALIAN [MISC] | false positive | AUSTRALIAN dễ gợi nhãn MISC vì liên quan đến quốc tịch, nhưng gold của câu này gán O. Đây là FP theo annotation; chưa đủ để khẳng định prediction vô lý về nội dung. Tần suất entity đang xét trong train: 1. |
| test 352: Contractors won 4-0 on aggregate . | O at predicted span | Contractors [ORG] | false positive | Cụm won 4-0 on aggregate gợi context thi đấu nên prediction ORG cho Contractors có vẻ hợp lý, trong khi gold gán O. Đây là lỗi theo bộ nhãn, đồng thời cho thấy sự mơ hồ của annotation. Tần suất entity đang xét trong train: 0. |
| test 358: EASTERN CONFERENCE | O at predicted span | EASTERN CONFERENCE [MISC] | false positive | Text chỉ có một tiêu đề hai word. Gold gán O nhưng model ghép cả cụm thành MISC; context ngắn chưa đủ để kết luận chắc chắn tại sao hai bên khác nhau. Tần suất entity đang xét trong train: 0. |

## 5 false negatives

| Text | Gold | Prediction | Error type | Explanation |
| --- | --- | --- | --- | --- |
| test 142: SOCCER - BLINKER BAN LIFTED . | BLINKER [PER] | No overlapping entity | false negative | BLINKER là PER theo gold, nhưng model bỏ sót trong headline ngắn. Tên được tách thành blink và er; đây là một quan sát về tokenization, không chứng minh alignment bị sai. Tần suất entity đang xét trong train: 0. |
| test 145: Blinker missed his club 's last two games after FIFA slapped a worldwide ban on him for appearing to sign contracts for both Wednesday and Udinese while he was playing for Feyenoord . | Blinker [PER] | No overlapping entity | false negative | Cùng tên Blinker xuất hiện trong câu có các tín hiệu như club, FIFA và hợp đồng cầu thủ, nhưng model vẫn bỏ sót. Context dài hơn trường hợp trước chưa bảo đảm tên được nhận ra. Tần suất entity đang xét trong train: 0. |
| test 189: RUGBY UNION - LITTLE TO MISS CAMPESE FAREWELL . | LITTLE [PER] | No overlapping entity | false negative | LITTLE là tên người theo gold, nhưng little cũng là một từ thông thường sau khi tokenizer chuyển chữ thường. Headline không có tên đầy đủ nên đây là trường hợp mơ hồ giữa tên riêng và từ thường. Tần suất entity đang xét trong train: 0. |
| test 200: League duties restricted the Barbarians ' selectorial options but they still boast 13 internationals including England full-back Tim Stimpson and recalled wing Tony Underwood , plus All Black forwards Ian Jones and Norm Hewitt . | Barbarians [ORG] | No overlapping entity | false negative | Gold coi Barbarians là tên đội ORG. Câu có các từ về thi đấu và cầu thủ nhưng model vẫn bỏ sót tên tập thể này; các tín hiệu context chưa giúp prediction đúng trong trường hợp này. Tần suất entity đang xét trong train: 0. |
| test 202: Barbarians - 15 - Tim Stimpson ( England ) ; 14 - Nigel Walker ( Wales ) , 13 - Allan Bateman ( Wales ) , 12 - Gregor Townsend ( Scotland ) , 11 - Tony Underwood ( England ) ; 10 - Rob Andrew ( England ) , 9 - Rob Howley ( Wales ) ; 8 - Scott Quinnell ( Wales ) , 7 - Neil Back ( England ) , 6 - Dale McIntosh ( Pontypridd ) , 5 - Ian Jones ( New Zealand ) , 4 - Craig Quinnell ( Wales ) , 3 - Darren Garforth ( Leicester ) , 2 - Norm Hewitt ( New Zealand ) , 1 - Nick Popplewell ( Ireland ) . | Barbarians [ORG] | No overlapping entity | false negative | Barbarians đứng đầu danh sách cầu thủ và vẫn nằm trong chunk đầu, không bị bỏ đi vì câu dài. Model không nhận ra tên đội ở đầu dòng liệt kê; không thể quy lỗi này cho việc mất word. Tần suất entity đang xét trong train: 0. |

## 5 boundary errors

| Text | Gold | Prediction | Error type | Explanation |
| --- | --- | --- | --- | --- |
| test 28: Cuttitta announced his retirement after the 1995 World Cup , where he took issue with being dropped from the Italy side that faced England in the pool stages . | 1995 World Cup [MISC] | World Cup [MISC] | boundary error | Model nhận World Cup là MISC nhưng gold còn bao gồm 1995. Lỗi nằm ở mép trái của entity, thay vì bỏ sót toàn bộ tên giải. Tần suất entity đang xét trong train: 0. |
| test 47: Syria : 24 - Salem Bitar , 3 - Bachar Srour ; 4 - Hassan Abbas , 5 - Tarek Jabban , 6 - Ammar Awad ( 9 - Louay Taleb 69 ) , 8 - Nihad al-Boushi , 10 - Mohammed Afash , 12 - Ali Dib , 13 - Abdul Latif Helou ( 17 - Ammar Rihawiy 46 ) , 14 - Khaled Zaher ; 16 - Nader Jokhadar . | Nader Jokhadar [PER] | Nader [PER] | boundary error | Model giữ Nader là PER nhưng gán Jokhadar thành ORG, trong khi gold ghép cả tên thành PER. Ranh giới hai chunk nằm ngay giữa hai word này; thiếu context giữa các chunk có thể góp phần nhưng chưa chứng minh được nguyên nhân duy nhất. Đây vừa có lỗi ranh giới vừa có lỗi loại entity. Tần suất entity đang xét trong train: 0. |
| test 48: FREESTYLE SKIING-WORLD CUP MOGUL RESULTS . | SKIING-WORLD CUP [MISC] | CUP [MISC] | boundary error | SKIING-WORLD chứa dấu gạch nối và được tách thành skiing, dấu gạch nối, world. Model chỉ giữ CUP nên thiếu phần đầu của entity; kiểm tra alignment vẫn giữ đủ label cho từng word. Tần suất entity đang xét trong train: 0. |
| test 137: SOCCER - ENGLISH F.A. CUP SECOND ROUND RESULT . | ENGLISH F.A. CUP [MISC] | ENGLISH [MISC] | boundary error | Model chỉ nhận ENGLISH là MISC, còn gold là cả ENGLISH F.A. CUP. F.A. bị tách thành nhiều subword nhưng vẫn có một word label; prediction sai ở việc không giữ đủ ranh giới phía sau. Tần suất entity đang xét trong train: 0. |
| test 139: Result of an English F.A. Challenge | English F.A. Challenge [MISC] | English [MISC] | boundary error | Text ngắn và kết thúc ngay ở Challenge. Model chỉ đánh dấu English, bỏ F.A. Challenge khỏi entity; đây cũng là lỗi thiếu phần sau của tên theo gold. Tần suất entity đang xét trong train: 0. |

## Kết luận

Model vẫn có thể nhận nhầm từ ngoài entity, bỏ sót entity và dự đoán thiếu hoặc thừa một phần tên. Boundary error tạo cả FP và FN trong exact entity scoring, nên không cộng ba nhóm ví dụ thành ba loại lỗi độc lập.

Một vài FP có prediction hợp với context nhưng không khớp gold; giữ nguyên annotation và phân biệt lỗi theo metric với sự mơ hồ của nhãn. Tần suất trong train, cách chia subword và context là các thông tin để phân tích, chưa chứng minh được nguyên nhân duy nhất của từng prediction sai. Alignment đã được kiểm tra giữ đủ word và đúng vị trí label; điều đó không đảm bảo model sẽ nhận diện đúng mọi entity.
