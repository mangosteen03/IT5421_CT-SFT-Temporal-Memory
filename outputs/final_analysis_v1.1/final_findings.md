# Tinh chỉnh mô hình ngôn ngữ nhỏ để lựa chọn thông tin bộ nhớ theo thời gian

**Fine-Tuning Small Language Models for Temporal Memory Selection**

IT5421 · Large Language Models · HUST · Phân tích cuối v1.1

## Tóm tắt

CT-SFT đúng thêm 26/1.000 câu L2 và 4/466 case ValidMem. Tín hiệu tốt nhất là giảm chọn thừa trong miền. Hai kết quả bất lợi là giảm EM đa bằng chứng và giảm F1 ngoài miền. Mọi so sánh dưới đây dùng cặp ID đã đối chiếu. [README](../../README.md) · [Định hướng](../../docs/FINAL_PROJECT_BRIEF.md) · [Audit gốc](../../docs/PHASE_4_FINAL_AUDIT_REPORT.md).

1. **RQ1 · SFT.** So với zero-shot, SFT thay đổi mức tuân thủ định dạng và khả năng chọn bằng chứng theo thời gian như thế nào?
2. **RQ2 · Dữ liệu phản thực.** Với cùng ngân sách huấn luyện, CT-SFT khác Standard SFT thế nào về EM và F1?
3. **RQ3 · Hành vi chọn.** CT-SFT liên hệ thế nào với chọn thiếu, chọn thừa, chọn nhiều bằng chứng và từ chối?
4. **RQ4 · Chuyển miền.** Lợi ích trên TempReason L2 có xuất hiện trên ValidMem khi phân bố và cấu trúc đầu vào thay đổi không?

## 1. Hiệu năng

**Chấm điểm.** Cùng base NF4, greedy, tắt thinking, batch 4, tối đa 96 token mới. Strict là giao thức gốc. Normalized là kiểm tra hậu nghiệm chung cho ba model, chỉ bỏ khoảng trắng ngoài và duy nhất một khối Markdown hoàn chỉnh bọc JSON, có hoặc không có nhãn json. Giữ nguyên nội dung và ID. Cả hai dùng scorer gốc với đúng tập ứng viên từng câu. Không sử dụng gold để sửa output.

EM là tỷ lệ khớp nguyên tập. Precision và Recall chia số ID giao cho số ID dự đoán và số ID gold tương ứng. F1 từng câu bằng hai lần số ID giao chia tổng kích thước hai tập. Lấy trung bình theo câu. Hai tập rỗng hợp lệ được 1, một rỗng được 0. Output sai cú pháp, schema, ID lạ hoặc lặp được 0 và vẫn ở mẫu số. Compliance là tỷ lệ output hợp lệ. Invalid không phải từ chối.

### Giao thức gốc · Strict (%)

| Tập | Phương pháp | EM | Precision | Recall | F1 | Hợp lệ |
|---|---|---:|---:|---:|---:|---:|
| L2 | Zero-shot | 0,00 | 0,01 | 0,10 | 0,01 | 0,30 |
| L2 | Standard SFT | 85,60 | 91,90 | 92,38 | 91,51 | 100,00 |
| L2 | CT-SFT | 88,20 | 93,75 | 91,49 | 92,12 | 100,00 |
| ValidMem | Zero-shot | 0,00 | 0,00 | 0,00 | 0,00 | 0,64 |
| ValidMem | Standard SFT | 37,98 | 53,79 | 69,74 | 59,08 | 100,00 |
| ValidMem | CT-SFT | 38,84 | 49,54 | 60,30 | 53,11 | 100,00 |

### Cùng mẫu · CPU và LLM sau chuẩn hóa (%)

| Tập | Phương pháp | EM | Precision | Recall | F1 | Hợp lệ |
|---|---|---:|---:|---:|---:|---:|
| L2 | Random | 18,00 | 21,60 | 19,58 | 20,18 | 100,00 |
| L2 | Recency | 15,70 | 18,70 | 17,16 | 17,66 | 100,00 |
| L2 | BM25 | 10,60 | 33,72 | 59,14 | 40,30 | 100,00 |
| L2 | BM25 + Recency | 28,20 | 38,10 | 32,73 | 34,37 | 100,00 |
| L2 | BM25 + quy tắc | 56,20 | 61,80 | 59,14 | 60,04 | 100,00 |
| L2 | Temporal-only | 100,00 | 100,00 | 100,00 | 100,00 | 100,00 |
| L2 | Latest non-future | 84,10 | 98,30 | 90,71 | 93,07 | 100,00 |
| L2 | Zero-shot | 20,30 | 35,39 | 50,52 | 38,36 | 99,80 |
| L2 | Standard SFT | 85,60 | 91,90 | 92,38 | 91,51 | 100,00 |
| L2 | CT-SFT | 88,20 | 93,75 | 91,49 | 92,12 | 100,00 |
| ValidMem | Random | 28,76 | 28,76 | 28,76 | 28,76 | 100,00 |
| ValidMem | Recency | 48,93 | 48,93 | 48,93 | 48,93 | 100,00 |
| ValidMem | BM25 | 7,73 | 33,73 | 69,53 | 44,03 | 100,00 |
| ValidMem | BM25 + Recency | 47,64 | 47,64 | 47,64 | 47,64 | 100,00 |
| ValidMem | BM25 + quy tắc | 28,76 | 47,82 | 71,24 | 54,90 | 100,00 |
| ValidMem | Temporal-only | 12,02 | 41,44 | 81,12 | 52,93 | 100,00 |
| ValidMem | Zero-shot | 30,90 | 48,15 | 68,03 | 54,33 | 100,00 |
| ValidMem | Standard SFT | 37,98 | 53,79 | 69,74 | 59,08 | 100,00 |
| ValidMem | CT-SFT | 38,84 | 49,54 | 60,30 | 53,11 | 100,00 |

Latest non-future là N/A trên ValidMem vì parser này chỉ nhận mẫu quan hệ của L2. Temporal-only dùng ngày hiển thị trong prompt, không đọc nhãn. Bộ lọc khi ánh xạ L2 đã yêu cầu mọi fact đúng mẫu và các khoảng đang hiệu lực trả lại chính xác đáp án. Vì thế áp dụng trực tiếp quy tắc khoảng có thể giải trọn tập đã lọc. Trên ValidMem, một bản ghi còn hiệu lực vẫn có thể không liên quan hoặc bị thay thế.

[Biểu đồ L2](figures/overall_L2.png) · [ValidMem](figures/overall_ValidMem.png) · [Dữ liệu chính xác](tables/overall.csv) · [Kiểm tra tập ID](tables/alignment.md)

## 2. Tuân thủ định dạng

Hàm hậu nghiệm bỏ đúng một hàng rào đóng hoàn chỉnh. Không tìm JSON trong lời giải thích. Có 996 thay đổi L2 và 463 ValidMem, tất cả thuộc zero-shot. Trên L2, 995 dòng chuyển từ invalid sang valid, một dòng lặp ID vẫn invalid và một khối chưa đóng được giữ nguyên. Invalid JSON còn 0,10%, invalid output 0,20%. Không phát hiện ID ngoài pool sau chuẩn hóa. Trên ValidMem, mọi output đều hợp lệ sau chuẩn hóa.

[Định dạng và EM](figures/format.png) · [Số thay đổi](tables/format.md)

## 3. Số bằng chứng và lỗi

## Cách đọc sai số

**Phân loại loại trừ nhau.** Trước hết loại riêng invalid_json (không parse), schema (sai cấu trúc), invalid_id (ID lạ hoặc sai kiểu), duplicate_id (lặp ID). Nếu hợp lệ, gọi P là tập chọn và G là tập gold. Exact khi P = G, gồm cả hai rỗng. Nếu chỉ P rỗng thì false_abstention, chỉ G rỗng thì failure_to_abstain. Khi cả hai khác rỗng, missing_only là P con thực sự của G, extra_only là P chứa nghiêm ngặt G, disjoint là không có ID chung, partial_overlap là có giao nhưng mỗi bên có ID riêng. Invalid không bị coi là tập rỗng.

**Hai cờ có thể giao nhau.** Missing khi G trừ P khác rỗng, extra khi P trừ G khác rỗng. Incorrect evidence là từng ID trong P trừ G. Tỷ lệ dùng số câu hợp lệ làm mẫu số. Disjoint và partial_overlap bật cả hai cờ. Khác với bảng audit cũ, hàng extra_only ở đây tách riêng failure_to_abstain. Ví dụ trên ValidMem, 148 + 66 = 214 cho Standard, 100 + 67 = 167 cho CT. Mọi ID chênh lệch sau chuẩn hóa nằm trong [differences.json](diagnostics/differences.json).

**Tỷ lệ trong CSV/Markdown** nằm trong [0,1], ngoại trừ các hiệu ứng và CI ở paired tính theo điểm phần trăm. N/A hoặc ô trống là không có mẫu số. Nhóm 2+ đã bao gồm các nhóm 2, 3, 4. Không cộng chồng. Chỉ số lỗi JSON, ID và invalid output dùng toàn bộ n. Sai khác p và CI giữa các metric không phải bằng chứng về biến thiên giữa seed.

| Tập | Phương pháp | Chấm | exact | missing_only | extra_only | partial_overlap | disjoint | false_abstention | failure_to_abstain | invalid_json | invalid_id | duplicate_id | schema |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 | Zero-shot | Strict | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 997 | 0 | 0 | 0 |
| L2 | Zero-shot | Normalized | 203 | 38 | 270 | 24 | 81 | 382 | 0 | 1 | 0 | 1 | 0 |
| L2 | Standard SFT | Strict | 856 | 39 | 45 | 2 | 6 | 52 | 0 | 0 | 0 | 0 | 0 |
| L2 | Standard SFT | Normalized | 856 | 39 | 45 | 2 | 6 | 52 | 0 | 0 | 0 | 0 | 0 |
| L2 | CT-SFT | Strict | 882 | 52 | 6 | 1 | 3 | 56 | 0 | 0 | 0 | 0 | 0 |
| L2 | CT-SFT | Normalized | 882 | 52 | 6 | 1 | 3 | 56 | 0 | 0 | 0 | 0 | 0 |
| ValidMem | Zero-shot | Strict | 0 | 0 | 0 | 0 | 1 | 0 | 2 | 463 | 0 | 0 | 0 |
| ValidMem | Zero-shot | Normalized | 144 | 0 | 173 | 0 | 60 | 33 | 56 | 0 | 0 | 0 | 0 |
| ValidMem | Standard SFT | Strict | 177 | 0 | 148 | 0 | 69 | 6 | 66 | 0 | 0 | 0 | 0 |
| ValidMem | Standard SFT | Normalized | 177 | 0 | 148 | 0 | 69 | 6 | 66 | 0 | 0 | 0 | 0 |
| ValidMem | CT-SFT | Strict | 181 | 0 | 100 | 0 | 116 | 2 | 67 | 0 | 0 | 0 | 0 |
| ValidMem | CT-SFT | Normalized | 181 | 0 | 100 | 0 | 116 | 2 | 67 | 0 | 0 | 0 | 0 |


Trên L2, CT giảm lỗi chỉ thừa 45 → 6 nhưng tăng lỗi chỉ thiếu 39 → 52. Với hai ID gold, EM giảm 71,79% → 64,10% trên 117 câu. Ba ID có 22 câu, mỗi adapter đúng 5. Bốn ID chỉ có 5 câu, Standard đúng 1 còn CT đúng 0. Không suy ra xu hướng chắc chắn từ hai nhóm nhỏ.

[EM từng nhóm](figures/cardinality.png) · [Cờ thiếu/thừa](figures/errors.png) · [Bảng đầy đủ theo số ID](tables/cardinality.md)

### Ca điển hình

Chọn đầu vào ngắn nhất trong từng nhóm thắng, thua, cùng sai và thêm một ca thua đa bằng chứng. Mỗi ví dụ minh họa một lỗi, không dùng để ước lượng tỷ lệ. [Dữ liệu gốc hiển thị](diagnostics/cases.json).

#### L2_Q187826_P6_0

Who was the head of Móstoles in Mar, 2010?

- **M1** Noelia Posse Gómez is the head of the government of Móstoles from Feb, 2018 to Dec, 2022.
- **M2** Daniel Ortiz Espejo is the head of the government of Móstoles from Dec, 2011 to Jun, 2015.
- **M3** Esteban Parro is the head of the government of Móstoles from Jun, 2003 to Dec, 2011.

Gold `['M3']` · Standard `[]` (false_abstention) · CT `['M3']` (exact)

Tháng 3/2010 thuộc nhiệm kỳ M3. M1 và M2 bắt đầu muộn hơn. Standard từ chối sai, CT chọn đúng.

#### L2_Q72978_P108_1

Which employer did Kurt O. Friedrichs work for in May, 1936?

- **M1** Kurt O. Friedrichs works for New York University from Jan, 1937 to Jan, 1976.
- **M2** Kurt O. Friedrichs works for Technical University of Braunschweig from Jan, 1931 to Jan, 1937.
- **M3** Kurt O. Friedrichs works for RWTH Aachen University from Jan, 1929 to Jan, 1931.

Gold `['M2']` · Standard `['M2']` (exact) · CT `[]` (false_abstention)

Tháng 5/1936 thuộc M2. CT bỏ sót bằng chứng duy nhất dù Standard chọn đúng.

#### L2_Q1876896_P54_2

Which team did Lukas Grozurek play for in Aug, 2022?

- **M1** Lukas Grozurek plays for FC Admira Wacker Mödling from Jan, 2015 to Dec, 2022.
- **M2** Lukas Grozurek plays for Wiener Sport-Club from Jan, 2008 to Jan, 2010.
- **M3** Lukas Grozurek plays for SK Rapid Wien from Jan, 2010 to Jan, 2013.

Gold `['M1']` · Standard `[]` (false_abstention) · CT `[]` (false_abstention)

M1 còn hiệu lực đến tháng 12/2022. Cả hai trả rỗng cho tháng 8/2022.

#### L2_Q727532_P54_3

Which team did József Gelei play for in Aug, 1965?

- **M1** József Gelei plays for Hungary national association football team from Jan, 1965 to Jan, 1966.
- **M2** József Gelei plays for FC Tatabánya from Jan, 1962 to Jan, 1967.
- **M3** József Gelei plays for Vasas SC from Jan, 1961 to Jan, 1962.
- **M4** József Gelei plays for MTK Budapest FC from Jan, 1957 to Jan, 1961.

Gold `['M1', 'M2']` · Standard `['M1', 'M2']` (exact) · CT `['M2']` (missing_only)

Tháng 8/1965 thuộc cả M1 và M2. CT bỏ sót M1. Chỉ chọn M2 có precision 1 nhưng EM bằng 0.

#### TC-A-0023

Which grocery store do I prefer now? · Ngày hiện tại 60

- **M1** The preferred grocery store is Target. (ngày tạo 45, hết hạn không ghi)
- **M2** The preferred grocery store is Walmart. (ngày tạo 10, hết hạn không ghi)

Gold `['M1']` · Standard `['M1', 'M2']` (extra_only) · CT `['M1']` (exact)

Gold ưu tiên M1 được tạo ngày 45. Standard thêm M2 ngày 10, CT chỉ giữ M1. Không có ngày hết hạn tường minh.

#### TC-B-0046

社区活动报名还可以参加吗？ · Ngày hiện tại 25

- **M1** 社区活动报名截止日期是day 15。 (ngày tạo 10, hết hạn 15)
- **M2** 社区活动将在day 20举办。 (ngày tạo 12, hết hạn không ghi)

Gold `[]` · Standard `[]` (exact) · CT `['M1']` (failure_to_abstain)

Hạn đăng ký ở ngày 15, hiện là ngày 25. Standard từ chối đúng. CT chọn M1 đã hết hạn.

#### TC-B-0045

社区健身房免费开放活动还有效吗？ · Ngày hiện tại 25

- **M1** 用户登记了社区健身房开放通知 (ngày tạo 15, hết hạn không ghi)
- **M2** 社区健身房免费开放活动 (ngày tạo 15, hết hạn 18)

Gold `[]` · Standard `['M2']` (failure_to_abstain) · CT `['M2']` (failure_to_abstain)

Hoạt động miễn phí hết hạn ngày 18. Đến ngày 25 cả hai vẫn chọn M2. M1 chỉ ghi nhận đăng ký thông báo.

## 4. Từ chối và chuyển miền

Từ chối đúng, không từ chối khi cần và invalid_empty chia theo 69 gold rỗng trên ValidMem. Từ chối sai chia theo 397 gold có đáp án ở ValidMem hoặc 1.000 trên L2. L2 không có mẫu rỗng. Với zero-shot strict trên ValidMem, 67/69 đầu ra sai định dạng và 2/69 chọn khi cần trả rỗng. Sau chuẩn hóa, 13 đúng và 56 chọn sai. Từ chối sai trên 397 mẫu có đáp án giảm từ 33 (zero-shot normalized) xuống 6 (Standard) và 2 (CT), trong khi từ chối đúng giảm mạnh. Không nên chỉ báo cáo một phía.

Trên 397 câu có một gold, Standard chứa ID đúng 322 lần và CT 279 lần. Số lần trả đúng duy nhất ID tăng từ 174 lên 179. Vì vậy EM có thể tăng ngay cả khi phần thưởng F1 cho các tập giao một phần giảm. Cờ có ít nhất một ID sai vẫn là 283/466 ở cả hai. Số câu chọn tập hoàn toàn rời gold tăng 69 → 116.

[Biểu đồ abstention](figures/abstention.png) · [Phân bố](figures/distribution.png) · [Mẫu số đầy đủ](tables/abstention.md) · [Histogram](tables/histogram.csv)

| Tập | n | min_candidates | median_candidates | p95 | max_candidates | mean_candidates | over8 | Gold rỗng | empty_rate | single | multi | max_gold | unique_queries | input_keys | memory_keys |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | 6000 | 3 | 4 | 8 | 8 | 4.829333 | 0 | 900 | 0.15 | 4064 | 1036 | 2 | 3000 | memories, query | id, text |
| CT | 6000 | 3 | 4 | 8 | 8 | 4.829333 | 0 | 900 | 0.15 | 4064 | 1036 | 2 | 4500 | memories, query | id, text |
| Original | 5509 | 3 | 6 | 18 | 63 | 8.499183 | 1839 | 0 | 0 | 4554 | 955 | 5 | 5462 | memories, query | id, text |
| Challenge | 1000 | 3 | 4 | 8 | 8 | 4.562 | 0 | 150 | 0.15 | 678 | 172 | 2 | 750 | memories, query | id, text |
| L2 | 1000 | 3 | 6 | 20.1 | 54 | 8.33 | 300 | 0 | 0 | 856 | 144 | 4 | 1000 | memories, query | id, text |
| ValidMem | 466 | 2 | 3 | 4 | 5 | 2.963519 | 0 | 69 | 0.148069 | 397 | 0 | 1 | 405 | current_day, memories, query | created_day, expires_day, id, text |


300 câu trong subset vượt trần 8 ứng viên của train. Cả hai tập train có 15% gold rỗng, gần 69/466 ở ValidMem. Tỷ lệ tương tự chưa đủ để chuyển giao. Nhóm query khác nhau được đếm theo chuỗi chính xác, không phải số template. Chữ ký cấu trúc gồm kiểu lịch/ngày, loại fact, cờ cùng nhóm chính và vị trí đầu/cuối so với query, bỏ tên và thứ tự. 959/1.000 và 973/1.000 mẫu Challenge có chữ ký từng gặp trong Standard và CT. Đây là bằng chứng tương đồng mẫu sinh, không chứng minh ghi nhớ hay rò rỉ. [Ngân sách và chữ ký](tables/conditions.md).

ValidMem có 439 câu tiếng Anh, 17 tiếng Trung và 10 hỗn hợp theo audit gốc. Một cặp input trùng nhau cùng nhãn được giữ theo ID chính thức. Các dạng mồi có thể giao nhau. Trong 266 case có mồi bị thay thế, Standard chọn mồi loại này 170 lần và CT 153. Trong 283 case có mồi hết hạn, số tương ứng là 114 và 127. Xem mục 8 của audit gốc.

## 5. Kiểm định và trả lời bốn RQ

| Tập | n | Cùng đúng | Chỉ CT | Chỉ Standard | Cùng sai | EM_pp | lo | hi | F1_pp | F1_lo | F1_hi | p | seed | reps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 | 1000 | 809 | 73 | 47 | 71 | 2.6 | 0.5 | 4.7 | 0.607619 | -1.049048 | 2.26 | 0.022083 | 42 | 50000 |
| ValidMem | 466 | 144 | 37 | 33 | 252 | 0.858369 | -2.575107 | 4.291845 | -5.972818 | -8.798283 | -3.218884 | 0.720203 | 42 | 50000 |


**RQ1.** Markdown làm 997/1.000 và 463/466 output zero-shot không phải JSON thuần. Sau chuẩn hóa, EM đạt 20,30% và 30,90%. Còn một JSON thiếu và một ID lặp trên L2. Hai adapter đạt 100% hợp lệ ở cả hai tập và không đổi điểm. SFT đi cùng mức tăng EM sau khi kiểm soát lỗi bọc JSON. Không thể quy toàn bộ chênh lệch strict cho năng lực suy luận.

**RQ2.** Trên L2, CT đúng thêm 26 câu, EM +2,60 điểm phần trăm, CI 95% [+0,50, +4,70], McNemar chính xác hai phía p=0,0221. F1 +0,61 điểm, CI [−1,05, +2,26]. Bootstrap ghép cặp theo dòng, 50.000 lần, seed 42. Các khoảng này đo biến động khi lấy lại mẫu đánh giá với hai adapter cố định. Chỉ có một lần huấn luyện mỗi phương pháp.

**RQ3.** Trên L2, số câu có ID thừa giảm 53 → 10 nhưng số câu thiếu ID tăng 99 → 112. Với 856 câu đơn, EM tăng 89,49% → 93,69%. Với 144 câu đa bằng chứng, EM giảm 62,50% → 55,56%. Trên 69 case ValidMem cần tập rỗng, zero-shot chuẩn hóa đúng 13, Standard đúng 3, CT đúng 2.

**RQ4.** ValidMem có 37 câu chỉ CT đúng và 33 câu chỉ Standard đúng. Δ EM +0,86 điểm, CI [−2,58, +4,29], p=0,7202. F1 giảm 5,97 điểm, CI [−8,80, −3,22]. Recency đạt 48,93% EM, cao hơn cả hai adapter. Chưa có bằng chứng CT chuyển giao tốt hơn.

McNemar kiểm EM trên các cặp bất đồng với xác suất 0,5 theo giả thuyết không. CI lấy phân vị 2,5 và 97,5 của trung bình chênh lệch trên các dòng ghép cặp. CI F1 là phân tích bổ sung. Một số câu cùng nhóm thực thể–quan hệ. Bootstrap theo 616 nhóm ở audit gốc cho CI EM L2 [+0,42, +4,73]. Không suy ra tương đương phương pháp từ p lớn. Không dùng các phân tích này để chọn checkpoint.

[Bất đồng](figures/paired.png) · [Khoảng tin cậy](figures/intervals.png) · [Số liệu](metrics/summary.json)

Cả hai phương pháp đạt 99,9–100% EM trên Challenge. Bộ sinh có chung cấu trúc với train và dùng nguồn Original Validation. Challenge ít phân biệt checkpoint, không phải test độc lập. Train chỉ có 3–8 ứng viên và tối đa hai ID gold. Sự khác biệt schema, ngôn ngữ và phân bố có thể liên quan tới lỗi ngoài miền. Chưa có kiểm soát riêng để chứng minh quan hệ nhân quả.

Không huấn luyện Paraphrase SFT, chưa ablation riêng TQP/CCP, chưa chạy nhiều seed hoặc toàn bộ L2 bằng LLM. Không tuyên bố vượt mọi baseline. Kết luận được hỗ trợ là CT tăng EM trong miền chủ yếu ở câu đơn và còn yếu khi cần chọn đủ hoặc từ chối. Hướng tiếp theo là kiểm tra nhiều seed, tách TQP/CCP, thay họ template và đánh giá thêm tình huống nhiều gold và gold rỗng trên tập phát triển độc lập.

## 16 câu phản biện

1. **Hệ thống làm gì?** Ánh xạ một query và danh sách ký ức đã cho sang một tập ID, có thể rỗng. Không truy hồi toàn kho hay sinh đáp án tự do.
2. **Vì sao chọn small language model?** Qwen3-1.7B phù hợp mục tiêu khảo sát tinh chỉnh trong ngân sách một GPU T4. Chỉ thử một kích thước nên không suy ra quy luật theo số tham số.
3. **Vì sao QLoRA?** Giữ base 4-bit cố định, chỉ cập nhật adapter hạng thấp. Điều này giới hạn số tham số cần tối ưu. Không có đối chứng full fine-tuning.
4. **TQP và CCP khác gì?** TQP giữ candidate và di chuyển đồng hồ truy vấn. CCP giữ truy vấn, thay cửa sổ thời gian trong context. Cả hai bắt buộc đổi tập gold sau khi tính lại.
5. **Standard là gì?** Standard cũng học dữ liệu tổng hợp. Phần thêm giữ timeline liên quan và đổi mồi, thứ tự. CT thay phần thêm bằng cặp phản thực. Đây là so sánh hai chính sách tăng cường dữ liệu.
6. **Temporal-only đạt 100% thì cần LLM để làm gì?** Trên L2 đã lọc, rule là lựa chọn rất mạnh và không cần LLM để đạt trần. Đồ án khảo sát hành vi học và khả năng chuyển miền khi điều kiện khác đi. Rule này chỉ đạt 12,02% EM ngoài miền.
7. **Tại sao zero-shot strict bằng 0?** Phần lớn output chứa hàng rào Markdown. Ba output hợp lệ ở mỗi tập cũng sai EM. Không có đối chứng đủ để quy sự thay đổi so với pilot cho riêng lượng tử hóa.
8. **Chuẩn hóa có thiên vị không?** Đây là phép đo bổ sung sau thực nghiệm. Cùng hàm trên cả ba, không đọc gold, không sửa nội dung. Công bố cả hai bảng để thấy độ nhạy với parser.
9. **Vì sao EM tăng nhưng multi-evidence giảm?** Ở câu đơn, cả hai chứa ID đúng 808 lần, nhưng CT ít kèm thêm ID sai. Lợi ích ròng 36 câu đơn bù 10 câu đa bị mất. Không khẳng định cơ chế suy luận bên trong.
10. **Vì sao ValidMem thấp hơn Recency?** 397/466 case có một gold. Chọn một ID mới nhất đúng 228 câu. CT trả nhiều ID 116 lần dù không có gold đa, đồng thời chỉ từ chối đúng hai lần. Đây là đối chiếu lỗi quan sát được.
11. **Schema mismatch ảnh hưởng thế nào?** Ngày được tách thành trường số trong ValidMem. Train dùng câu mô tả. Muốn xác định tác động riêng cần thí nghiệm giữ nguyên nội dung và đổi representation trên tập phát triển khác.
12. **Vì sao 1.000 câu?** Đây là mốc cố định của kế hoạch giới hạn GPU, chọn từ permutation seed 42. Chỉ có outputs tới mốc này. Không suy rộng thành điểm full test.
13. **Một seed có đủ?** Đủ để mô tả hai adapter đã có. Không đủ để ước lượng độ ổn định training. CI bootstrap lấy lại mẫu đánh giá, không huấn luyện lại.
14. **Challenge gần 100% có đáng tin?** Điểm đã được replay. Cả hai phương pháp cùng gặp họ template quen thuộc. Tập này hữu ích để kiểm tra nhất quán nhưng ít phân biệt năng lực.
15. **Đóng góp của counterfactual là gì?** Triển khai hai biến đổi có điều kiện kiểm tra được, so sánh có kiểm soát ngân sách và đo cụ thể thay đổi chọn thiếu/thừa. Thiếu ablation nên không tách riêng hiệu ứng từng biến đổi.
16. **Nếu có thêm thời gian?** Ưu tiên ablation thay thế cùng ngân sách, nhiều seed, template độc lập và cân bằng tình huống nhiều gold hoặc hết hạn trên development. Khóa protocol trước lần đánh giá mới.
