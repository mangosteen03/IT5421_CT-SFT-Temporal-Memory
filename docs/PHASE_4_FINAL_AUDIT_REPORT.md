# Beyond Recency · Kiểm toán kết quả Phase 4

**IT5421 · Qwen3-1.7B · seed 42 · kiểm tra ngoại tuyến bằng CPU**

## 1. Kết luận đã xác nhận

**CT-SFT tăng EM 2,60 điểm phần trăm trên 1.000 mẫu TempReason, chủ yếu nhờ ít chọn thừa.** Trên 856 câu có một đáp án, cả hai model đều lấy được ID đúng trong 808 câu. CT-SFT trả về đúng duy nhất ID đó ở 802 câu, Standard ở 766 câu. Với 144 câu cần nhiều ID, CT-SFT đúng ít hơn 10 câu.

**Chưa chứng minh được lợi ích chuyển miền.** Trên toàn bộ 466 case ValidMem, CT-SFT tăng ròng 4 câu đúng nhưng F1 giảm 5,97 điểm. Cả hai model rất hiếm khi từ chối chọn evidence trên những case cần trả tập rỗng.

**Hai bất thường cần công bố cùng bảng điểm.** Zero-shot vi phạm định dạng do bọc JSON trong Markdown. Challenge Validation có độ tương đồng cấu trúc rất cao với dữ liệu sinh cho cả hai phương pháp. Không phát hiện rò rỉ train–test trực tiếp theo các phép kiểm tra ở mục 6. Không thể xác định cơ chế bên trong model từ prediction đã lưu.

## 2. Nguồn gốc và tính toàn vẹn

- [ZIP gốc](../outputs/phase4/ct-sft-phase4-20261222-162027.zip) có SHA-256 `fe9d131342231cd937e719b6c2b04081931f63bc09074aaa3651d4f72777067c`, trùng giá trị yêu cầu và output cell export. Đã kiểm trước khi giải nén bằng CRC, đường dẫn an toàn, tên duy nhất, không symlink và parse các JSON/JSONL. Có 1.154 entry gồm 24 thư mục và 1.130 file. Từng file giải nén khớp byte trong ZIP.
- [Notebook đã chạy](../outputs/phase4/Colab_Phase4_Evaluation.ipynb) được sao chép nguyên byte, giữ outputs và thứ tự thực thi 1–11. SHA-256 `6b39153c5a9a63aae0a288dcf635caa20ddf2f41abd33792a89a91de7c3cb122`. Bản dùng để triển khai ở notebooks/ giữ nguyên.
- [Execution lock](../outputs/phase4/ct-sft-phase4/execution_lock.json), [benchmark](../outputs/phase4/ct-sft-phase4/benchmark.json), [log](../outputs/phase4/ct-sft-phase4/execution.jsonl) và [cấu hình](../configs/final_evaluation.yaml) khớp định danh. Gói upload có SHA-256 `187f4e6cd0f92b213e84dfdcd116d72d6a131ff95f5e1c745c19219ccb3f60f5`. Tất cả file trong gói khớp bản local. Đã đối chiếu hash code, cấu hình, tokenizer, dữ liệu và manifests. Log khóa batch trước lượt test đầu tiên, chạy ValidMem trước TempReason.
- Môi trường ghi nhận Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.56.2, PEFT 0.17.1, bitsandbytes 0.51.0. Cùng Qwen/Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 double quantization, FP16 compute, left padding, không thinking, greedy một beam, tối đa 96 token mới trong tổng 3.072. Batch 4 và 8 cho kết quả khác nhau ở 1/16 prompt zero-shot và 0/16 với mỗi adapter. Chọn batch 4 chung đúng quy tắc.
- So sánh sáu run.json với lock và manifest. Đối chiếu selected.json, run.json, locked.json và hai file từng best_adapter với bản Phase 3 ở ~/Downloads/ct-sft-phase3. Standard step 750, CT step 375. SHA-256 trọng số lần lượt là `bcd24ddb40b38ceff52ca7f7379f53e8a792d380a0be7703e2a95a1b787f7407` và `4d9f77bba58b7f2a227b03beec8b12af6657a7232679c2edf2fbeffc5b081753`. Zero-shot load trực tiếp base, không gắn LoRA. Đây là xác minh từ mã và dấu vết thực thi. ZIP không chứa snapshot toàn bộ tensor trong GPU.
- Đã kiểm 1.101 batch, gồm 250 × 3 trên TempReason và 117 × 3 trên ValidMem. Kiểm digest, ID, thứ tự, mẫu cuối batch và số raw strings. Tính lại 4.398 prediction từ chuỗi gốc và gold của dataset, so sánh từng trường với predictions.jsonl, sau đó so sánh metrics ở cả 9 mốc đã lưu, kể cả 500 và English-only. **Không sai lệch.** Mốc 500 là tiền tố của 1.000, không cộng hai lần. Các dòng complete sau cùng có peak null là lúc đọc cache.
- Đầu vào chung được tạo bởi [visible](../src/validation.py), [messages](../src/prompts.py) và [public, load, generate](../src/evaluation.py). Cả ba model dùng cùng pool, thứ tự, ID trung tính và cách serialize trong mỗi dataset. ValidMem thêm ngày hiện tại, ngày tạo và hạn. Không thấy gold, reverse map, loại decoy hay thông tin audit trong input. File batch không lưu bản sao prompt từng lượt, nên tính đồng nhất này dựa trên code và hash dữ liệu.

## 3. Kết quả chính thức tính lại

Mọi số ở bảng dưới là %, trừ số câu và latency. EM so tập ID. P/R/F1 là trung bình theo mẫu. Output sai định dạng nhận 0 và ở lại mẫu số. Hai tập rỗng hợp lệ được 1. Latency là tổng thời gian sinh đã phân bổ theo batch, tính trung bình trên mẫu, không gồm tải model. Nguồn là [TempReason](../outputs/phase4/ct-sft-phase4/tempreason/) và [ValidMem](../outputs/phase4/ct-sft-phase4/validmem/).

| Tập | Model | Đúng | EM | P | R | F1 | JSON lỗi | ms/mẫu |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L2 subset | Zero-shot | 0/1.000 | 0 | 0,006 | 0,10 | 0,011 | 99,70 | 662,7 |
| L2 subset | Standard | 856/1.000 | 85,60 | 91,90 | 92,38 | 91,51 | 0 | 622,2 |
| L2 subset | CT | 882/1.000 | 88,20 | 93,75 | 91,49 | 92,12 | 0 | 605,8 |
| ValidMem | Zero-shot | 0/466 | 0 | 0 | 0 | 0 | 99,36 | 380,9 |
| ValidMem | Standard | 177/466 | 37,98 | 53,79 | 69,74 | 59,08 | 0 | 436,7 |
| ValidMem | CT | 181/466 | 38,84 | 49,54 | 60,30 | 53,11 | 0 | 427,0 |

Tất cả 6 lượt có invalid ID bằng 0 và invalid output bằng invalid JSON. Coverage của phạm vi chạy là 100%. L2 gồm 1.000 ID đầu của permutation seed 42 trên 5.384 mẫu mapping thành công từ 5.397 bản ghi gốc, chiếm **18,57% tập đủ điều kiện**. Không có kết quả 2.000 hoặc full L2. ValidMem gồm 466/466. Phân tích phụ 439 case tiếng Anh cho EM/F1 lần lượt là 39,86/61,66 với Standard, 40,77/55,62 với CT và 0/0 với zero-shot.

## 4. Kiểm định ghép cặp cho EM

Ghép bằng manifest và xác minh cùng sample ID. Hiệu ứng là CT trừ Standard. Bootstrap percentile 95%, 50.000 lần lấy mẫu có hoàn lại cùng chỉ số cho cả hai model, NumPy default_rng(42). McNemar chính xác hai phía dùng phân bố nhị thức p=0,5 trên cặp bất đồng. Đơn vị chênh lệch là điểm phần trăm.

| Tập | Cùng đúng | Chỉ CT đúng | Chỉ Standard đúng | Cùng sai | Δ EM | CI 95% | p |
|---|---:|---:|---:|---:|---:|---|---:|
| L2 1.000 | 809 | 73 | 47 | 71 | +2,60 | [+0,50, +4,70] | 0,02208 |
| ValidMem 466 | 144 | 37 | 33 | 252 | +0,86 | [−2,58, +4,29] | 0,72020 |

L2 có 616 nhóm entity–relation. Kiểm tra độ nhạy bằng cách bootstrap 616 nhóm, giữ toàn bộ thành viên và chia tổng chênh lệch cho số dòng được lấy, cho CI [+0,42, +4,73]. McNemar theo dòng giả định các cặp độc lập, có thể bị ảnh hưởng bởi câu hỏi cùng nhóm. Với hai phép kiểm EM, hiệu chỉnh Holm cho p xấp xỉ 0,0442 và 0,7202. Đây là phân tích hậu nghiệm trên hai model cố định, không đo bất định qua seed training. Không kiểm định F1 hoặc từng subgroup. Không suy ra tương đương từ p lớn.

## 5. Zero-shot và lỗi định dạng

[Scorer](../src/metrics.py) gọi json.loads trên toàn bộ output và yêu cầu một khóa selected_memory_ids với ID hợp lệ, không trùng. [Pilot](../outputs/predictions/pilot_v11/configuration.json) và Phase 4 dùng cùng hash GPU encoder, prompt, validation và metrics, cùng chat template, revision, greedy, batch 4 và giới hạn 96. Pilot dùng FP16 không NF4, Torch 2.7.1+cu126. Phase 4 có NF4 và stack CUDA/Torch khác.

| Nguồn | Invalid JSON | Bắt đầu bằng hàng rào Markdown json | Khối đóng đầy đủ |
|---|---:|---:|---:|
| Pilot validation 500 | 2 | 0 | 0 |
| Phase 4 L2 1.000 | 997 | 997 | 996 |
| Phase 4 ValidMem 466 | 463 | 463 | 463 |

Ví dụ đầu tiên trong [L2 zero-shot](../outputs/phase4/ct-sft-phase4/tempreason/zero_shot/1000/predictions.jsonl), L2_Q622443_P286_3, trả về nguyên khối sau.

~~~~text
```json
{"selected_memory_ids": []}
```
~~~~

**Nguyên nhân trực tiếp đã xác nhận** là dấu Markdown khiến toàn chuỗi không phải JSON thuần. Có một output L2 dừng giữa ID và không đóng khối. Không có stop reason để xác nhận bị cắt bởi giới hạn token. Ba output hợp lệ trên mỗi tập đều sai EM. Invalid output không được coi là abstention hợp lệ.

**Kiểm tra cùng prompt.** Cả 16/16 prompt validation của benchmark zero-shot đều có hàng rào ở cả hai batch size. Ba public input trùng pilot là L2_Q494915_P488_0, L2_Q1408_P6_4 và L2_Q1408_P6_6. Cả ba từ JSON thuần chuyển sang khối Markdown. Hai trường hợp giữ nguyên nội dung ID. Do đó hiện tượng cũng xuất hiện khi giữ nguyên câu hỏi và candidate. Không thể quy hết cho thay đổi dataset. Chưa có đối chứng chỉ thay quantization, nên không kết luận NF4 là nguyên nhân duy nhất.

**Chẩn đoán hậu nghiệm, không thay điểm**. Chỉ bóc đúng một khối Markdown json đóng hoàn chỉnh bao trọn chuỗi và gọi lại cùng scorer trong bộ nhớ. Không sửa ID, không lọc dòng sai, không thay evaluator. L2 còn 1 JSON thiếu và 1 duplicate ID, có 998 output hợp lệ, EM 203/1.000 = 20,30%, F1 38,36%. ValidMem có 466 output hợp lệ, EM 144/466 = 30,90%, F1 54,33%. Không dùng các số này thay bảng chính hoặc chọn cách parse có lợi. Điều này cho thấy EM nghiêm ngặt phản ánh cả tuân thủ giao thức lẫn chọn evidence. Không diễn giải 0% là model không biết gì về thời gian.

## 6. Kiểm tra rò rỉ dữ liệu

**Rò rỉ đã xác nhận giữa training và các tập đánh giá hoặc giữa validation và test: chưa phát hiện** theo các phép đo dưới đây. Điều này không bảo đảm tuyệt đối không có trùng ngữ nghĩa hoặc nhiễm dữ liệu pretraining.

Đã kiểm từng cặp trong 9 tập gồm L2 train đã map 15.974, Common 3.000, Standard/CT/Paraphrase mỗi tập 6.000, Original Validation 5.509, Challenge 1.000, L2 Test đủ 5.384 và ValidMem 466. Paraphrase là dữ liệu đối chứng chưa dùng huấn luyện. So ID, parent gồm donor, nhóm entity–relation, entity riêng, query chuẩn hóa chữ thường và khoảng trắng, query che ngày, context bỏ thứ tự, public input, query kèm context bỏ thứ tự và từng câu fact. Bảng đầy đủ trong [kết quả replay](../outputs/phase4_audit/results.txt), dòng intersection chỉ in khóa khác 0.

| Đối chiếu | Chung parent | Chung nhóm | Trùng public input | Nhận định |
|---|---:|---:|---:|---|
| Mỗi training variant với Original | 0 | 0 | 0 | Có 11 entity trùng riêng |
| Mỗi training variant với Challenge | 0 | 0 | 0 | Có 6 entity trùng riêng |
| Mỗi training variant với full L2 Test | 0 | 0 | 0 | Có 16 entity trùng riêng |
| Original với Challenge | 873 | 476 | 0 | Dẫn xuất có chủ đích |
| Original với full L2 Test | 0 | 0 | 0 | Có 8 entity trùng riêng |
| Challenge với full L2 Test | 0 | 0 | 0 | Có 3 entity trùng riêng |
| ValidMem với từng tập L2 | 0 | 0 | 0 | Không thấy trùng text theo các khóa trên |

- Tất cả parent chính và donor của ba variant nằm trong train. Cả ba dùng chung 5.223 nguồn khi tính thêm donor, 2.435 nhóm và 3.000 public inputs Common theo thiết kế. Không có public input trùng lặp trong từng variant. Trên các tệp L2 thô, cả 5.397 câu test không trùng ID, nhóm, câu hỏi hoặc context nguyên văn với 16.017 train hay 5.521 validation.
- Challenge lấy 500 parent chính từ Original. Cả 873 nguồn gồm donor thuộc Original và không trùng nhóm pilot. Hai thành phần của selection score không độc lập thống kê. Việc chia sẻ nguồn validation phù hợp thiết kế. Benchmark kỹ thuật dùng 16 input validation, không có nhãn trong file benchmark.
- Không thể gọi split là entity-disjoint. Các entity chung có relation khác. Không có bằng chứng từ các khóa đã kiểm tra về chuyển nhãn test sang training. Việc che ngày chỉ là proxy thô, không phát hiện mọi paraphrase.
- Trùng nội bộ có thật. L2 train gốc đã map có 15.973 public inputs khác nhau, Original có 5.508. L2 Test có 5.384 public inputs, còn 5.352 khi bỏ thứ tự candidate. Prefix 1.000 vẫn có 1.000 đầu vào khác nhau khi bỏ thứ tự. ValidMem có 465 public inputs. TC-A-0167 và TC-A-0168 có cùng input và gold M3, ID nguồn khác nhau. Khi giữ metadata ngày và bỏ thứ tự vẫn còn 465. Giữ nguyên 466 case và ghi nhận phụ thuộc này.
- ValidMem cung cấp pool là hợp của gold và các nhóm decoy. Mã chỉ đưa ID trung tính, mô tả và thông tin ngày được phép vào prompt. Kết quả đo **chọn trong candidate pool được cung cấp**, không đại diện tìm kiếm trên toàn kho 1.393 memories.

## 7. Điều tra Challenge Validation

### Dữ liệu và tính đúng của nhãn

Đối chiếu [manifest](../outputs/results/phase2_challenge_validation_manifest.json), provenance, 1.000 public inputs, 500 cặp và cache của bốn checkpoint. 350 closed, 150 open, 200 supersedure, 150 expiration, 150 empty. Calendar và day mỗi loại 500. Có 150 tập rỗng, 678 tập đơn, 172 tập đôi, không có gold từ 3 ID trở lên. Số candidate từ 3 đến 8, trong đó 790/1.000 mẫu chỉ có 3–5 candidate.

[Parser kiểm tra độc lập với hàm sinh nhãn](../src/phase2_audit.py) đọc query và text hiển thị, áp dụng biên inclusive, điều kiện entity–relation và cập nhật độc quyền. Kết quả khớp 1.000/1.000 gold sets và mỗi mẫu có đúng một distractor khác entity đang hợp lệ. Đây là kiểm tra theo ngữ pháp của generator, không phải đánh giá độc lập bởi người. Tất cả 250 TQP giữ facts và đổi query, 250 CCP giữ query và đổi facts với cùng identity nguồn. 500/500 cặp đổi gold set. Có 1.000 public inputs khác nhau kể cả khi bỏ thứ tự.

### Tính lại prediction theo cặp

Đã xác minh bốn checkpoint theo commit, khóa cache, manifest, 1.000 batch raw, 4.000 dòng chấm lại và file predictions. Mỗi cặp chỉ nhận điểm khi cả hai thành viên đều đúng. CPA dưới đây dùng mẫu số 250 mỗi kỹ thuật.

| Model | Step | Original EM | Challenge EM | CPA TQP | CPA CCP | CPA chung |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 375 | 81,45% | 1.000/1.000 | 250 | 250 | 100% |
| Standard | 750 | 83,45% | 999/1.000 | 249 | 250 | 99,8% |
| CT | 375 | 84,82% | 1.000/1.000 | 250 | 250 | 100% |
| CT | 750 | 83,79% | 1.000/1.000 | 250 | 250 | 100% |

Cả bốn checkpoint đều đổi tập prediction ở 500/500 cặp, không chọn distractor khác entity nào. Đổi prediction chưa đủ để tính CPA. Lỗi duy nhất là **validation_00332_common** của Standard 750, một cặp TQP dạng open, calendar. Tháng 12/1917, Rangers F.C. (M4, 08/1909–01/1923) và Portsmouth F.C. (M6, từ 05/1916) cùng hợp lệ. Model chỉ trả M6. Không có tín hiệu cho phép suy diễn M6 thay thế M4. Lỗi này nằm trong nhóm multi-evidence, không phải lỗi JSON.

### Template bias và khả năng giải thích saturation

1. [make_meta và materialize](../src/augmentation.py) dùng chung họ generator cho train và Challenge. Training Standard lẫn CT có câu mở đầu “In this scenario”, Challenge dùng “Using this timeline”. Cùng cấu trúc fact, tín hiệu “onward”, “expires at the end” và “sole appointment”, một donor khác entity và các cửa sổ quyết định được dựng có quy tắc. Chỉ thay câu mở đầu chưa tạo held-out generator.
2. Đo cấu trúc thô bằng format và đa tập các cặp (loại fact, có cùng nhóm chính hay không), bỏ thứ tự và tên. 1.000/1.000 mẫu có cấu trúc này trong từng training variant Standard và CT. Nếu thêm dấu so sánh từng start/end với query và ký hiệu riêng cho đầu mở, số mẫu khớp còn **959/1.000 Standard và 973/1.000 CT**. Đây là chỉ báo hậu nghiệm dùng metadata, không phải feature model được cung cấp. Khi đòi khoảng cách tháng chính xác tính từ query cho mọi fact, cùng kiểu và cùng cờ nhóm, chỉ còn 1 và 2 mẫu. Cấu trúc tương tự không đồng nghĩa bản sao.
3. Parser theo grammar tái tạo 100% từ nội dung công khai. Chọn cố định M1 chỉ đúng 163/1.000. Latest Non-future Relevant đúng 727/1.000. Gold xuất hiện ở cả M1 đến M8. Các phép đối chứng này loại trừ hai quy tắc đơn giản như lời giải đầy đủ, không loại trừ mọi shortcut. Chưa có inference đảo vị trí để đo độ nhạy.
4. Standard đã đạt 100% ngay step 375. Do đó không thể gán saturation riêng cho TQP/CCP. Các model đều có thể học cách xử lý các template chính từ Common. Đây là giải thích phù hợp với dữ liệu, chưa chứng minh chiến lược model thực sự dùng.
5. Giữ nguyên tiêu chí 0,5 × EM Original + 0,5 × EM Challenge, tie chọn sớm. Challenge chỉ làm giảm 0,0005 điểm của Standard 750 so với trường hợp hoàn hảo, không đảo thứ hạng. Chọn chỉ theo Original cũng sẽ giữ Standard 750 và CT 375. Challenge là phép kiểm nhất quán trên phân bố tổng hợp dùng cho selection. Không coi đây là bằng chứng độc lập về transfer.

## 8. Phân tích lỗi của selected adapters

### TempReason L2 · subset cố định

| Nhóm | n | Standard đúng | CT đúng |
|---|---:|---:|---:|
| Một evidence | 856 | 766 (89,49%) | 802 (93,69%) |
| Nhiều evidence | 144 | 90 (62,50%) | 80 (55,56%) |
| Đúng 2 evidence | 117 | 84 | 75 |
| Đúng 3 evidence | 22 | 5 | 5 |
| Đúng 4 evidence | 5 | 1 | 0 |
| Query tại biên | 98 | 36 (36,73%) | 37 (37,76%) |
| Ngoài biên chính xác | 902 | 820 (90,91%) | 845 (93,68%) |

Nhóm biên có thể giao với nhóm nhiều evidence. Không cộng các hàng chồng lấn hoặc diễn giải cờ boundary như nguyên nhân. Tăng ròng 36 mẫu đơn và giảm 10 mẫu nhiều ID. Chênh lệch ở biên chỉ một câu. Tổng ID được chọn giảm từ 1.117 xuống 1.051.

| Lỗi loại trừ lẫn nhau | Standard | CT |
|---|---:|---:|
| Từ chối sai khi gold khác rỗng | 52 | 56 |
| Chọn tập con khác rỗng, thiếu ID | 39 | 52 |
| Chọn tập cha, thừa ID | 45 | 6 |
| Vừa thiếu vừa thừa, có giao | 2 | 1 |
| Hai tập khác rỗng không giao | 6 | 3 |

False abstention tăng 5,20% → 5,60%. Abstention accuracy không xác định do không có gold rỗng. L2_Q504069_P488_2 có gold M4, Standard trả rỗng và CT trả M4. L2_Q711174_P39_2 có gold M1/M3/M4/M6, Standard đúng đủ, CT bỏ M3. Các ID là cục bộ theo từng câu.

### ValidMem · 466 case

| Nhóm | n | Standard | CT |
|---|---:|---:|---:|
| Từ chối đúng trên gold rỗng | 69 | 3 (4,35%) | 2 (2,90%) |
| EM khi gold có một ID | 397 | 174 (43,83%) | 179 (45,09%) |
| Từ chối sai khi có đáp án | 397 | 6 (1,51%) | 2 (0,50%) |
| Prediction có ≥2 ID | 466 | 168 | 116 |
| Part A đúng | 170 | 46 | 68 |
| Part B đúng | 196 | 92 | 81 |
| Part C đúng | 100 | 39 | 32 |

Không có multi-gold trong ValidMem. Mọi prediction nhiều ID đều sai EM nhưng vẫn có thể nhận F1 từng phần. Trên 397 câu có đáp án, Standard chứa được ID đúng ở 322 câu, CT ở 279 câu. Trong đó Standard chọn đúng kèm ID thừa ở 148 câu, CT ở 100 câu. Vì vậy CT có thêm 5 exact match đơn dù mất 43 lượt chứa evidence đúng. Trên toàn tập, các lỗi thừa thuần túy kể cả khi gold rỗng giảm 214 → 167, trong khi tập khác rỗng hoàn toàn không giao tăng 69 → 116. Điều này giải thích EM nhích lên đồng thời Recall và F1 giảm.

Đối chiếu reverse map với ID nguồn, đếm case chọn ít nhất một decoy cùng loại trong số case có loại đó. Các nhóm có thể giao nhau.

| Decoy | Case có loại này | Standard chọn | CT chọn |
|---|---:|---:|---:|
| Superseded | 266 | 170 | 153 |
| Expired | 283 | 114 | 127 |
| Irrelevant | 306 | 8 | 13 |

TC-A-0002 có gold M1. Standard trả M1/M2, CT trả M1. TC-A-0101 có gold M1. Standard trả M1, CT trả M1/M3. Chưa có cơ sở nói CT cải thiện đồng đều mọi loại xung đột.

## 9. Giới hạn, điều chỉnh đề xuất và nội dung bảo vệ

**Có thể trình bày.** Với cùng ngân sách và một seed, CT-SFT tăng EM trên prefix L2 cố định, giảm chọn thừa, đánh đổi khả năng thu hồi nhiều evidence. Hai adapter gần như luôn đúng trên Challenge đã dùng để chọn checkpoint. Trên ValidMem, chênh lệch EM nhỏ và thiếu bằng chứng thống kê về ưu thế. F1 của Standard cao hơn. Nêu riêng mức tuân thủ JSON và chất lượng chọn evidence.

**Đối chứng cần công khai.** [CPU baselines](../outputs/phase4_local/cpu_summary.json) cho temporal-only 5.384/5.384 trên L2 đã map, do đó cũng đúng 1.000/1.000 trên prefix. Recency đạt 228/466 = 48,93% EM trên ValidMem, cao hơn cả hai adapter. Temporal-only chỉ đạt 56/466 trên ValidMem. Không tuyên bố LLM vượt mọi heuristic. Với các baseline khác, cần lọc đúng cùng 1.000 ID trước khi đặt cạnh L2 subset.

**Chưa được hỗ trợ.** Không khẳng định thắng trên toàn L2, cải thiện chuyển miền, giải quyết abstention, vượt paraphrase, hiệu quả riêng của TQP hoặc CCP, ổn định qua nhiều seed, hoặc khả năng suy luận nhân quả dựa trên Challenge. Chưa có bằng chứng zero-shot hoàn toàn mất khả năng chọn evidence hay NF4 tự nó gây lỗi.

**Đề xuất cho nghiên cứu sau.** Đăng ký trước cả strict và parser phụ, lưu token đầu ra và stop reason. So sánh FP16/NF4 trên cùng validation prompts và cùng stack. Dùng generator và surface templates độc lập cho challenge mới, thay số lượng donor, hoán vị ID, thêm nhiều gold và trường hợp biên. Đánh giá lại abstention trên dữ liệu phát triển riêng. Không chọn lại checkpoint hoặc sửa prompt/nhãn dựa trên các kết quả này. Giữ nguyên các bảng và artifact hiện tại.

## 10. Tái lập audit

Chạy từ project root bằng môi trường Python local có NumPy, SciPy và các dependency hiện có. Cần bản sao Phase 3 đầy đủ tại `outputs/phase3/ct-sft-phase3/`. Hai script chỉ đọc dữ liệu và in kết quả ra stdout. Không gọi model, không ghi vào kết quả gốc.

~~~bash
PYTHONPATH=. python outputs/phase4_audit/replay.py
PYTHONPATH=. python outputs/phase4_audit/checks.py
~~~

- [Replay và thống kê](../outputs/phase4_audit/replay.py) · [Output đầy đủ](../outputs/phase4_audit/results.txt)
- [Kiểm tra bổ sung](../outputs/phase4_audit/checks.py) · [Output bổ sung](../outputs/phase4_audit/checks.txt)
- [Experimental protocol](EXPERIMENT_PROTOCOL.md) · [Thiết kế Phase 2](PHASE_2_REPORT.md) · [Cấu hình Phase 4](../configs/final_evaluation.yaml)
