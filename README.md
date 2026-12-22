# Tinh chỉnh mô hình ngôn ngữ nhỏ để lựa chọn thông tin bộ nhớ theo thời gian

**Fine-Tuning Small Language Models for Temporal Memory Selection**

IT5421 · Large Language Models · HUST · Phân tích cuối v1.1

Đồ án tập trung vào việc tinh chỉnh mô hình ngôn ngữ nhỏ Qwen3-1.7B để lựa chọn thông tin phù hợp từ tập bộ nhớ ứng viên dựa trên nội dung và tính hợp lệ tại thời điểm truy vấn. Nhóm triển khai phương pháp CT-SFT sử dụng hai kỹ thuật tăng cường dữ liệu phản thực TQP và CCP, sau đó đánh giá hiệu quả so với Standard SFT trên TempReason L2 và ValidMem.

**Kết quả chính.** Trên 1.000 câu L2, CT-SFT tăng EM từ 85,60% lên 88,20%. Trên ValidMem, F1 giảm từ 59,08% xuống 53,11%.

## Bài toán, động lực và phạm vi

Truy vấn có thể hỏi về một thời điểm trong quá khứ. Bản ghi mới nhất có thể chưa có hiệu lực tại thời điểm đó. Nhiều bản ghi cũng có thể cùng đúng. Với truy vấn q và danh sách ứng viên có ID trung tính, mô hình phải trả về **tất cả và chỉ những ID phù hợp về nội dung và thời gian**, dưới dạng `{"selected_memory_ids":["M2"]}`. Nếu không có bằng chứng hợp lệ, danh sách phải rỗng.

Mục tiêu là đo ảnh hưởng của tăng cường dữ liệu phản thực lên lựa chọn bằng chứng. Nhóm xây dựng ánh xạ bằng chứng, huấn luyện hai adapter, so sánh trên cùng mẫu, tách lỗi định dạng khỏi lỗi chọn và kiểm tra chuyển miền. Ứng viên được cung cấp sẵn. Truy hồi toàn kho, sinh câu trả lời, lưu trữ, cập nhật bộ nhớ và xây dựng agent hoàn chỉnh nằm ngoài phạm vi.

## Câu hỏi nghiên cứu

1. **RQ1 · SFT.** So với zero-shot, SFT thay đổi mức tuân thủ định dạng và khả năng chọn bằng chứng theo thời gian như thế nào?
2. **RQ2 · Dữ liệu phản thực.** Với cùng ngân sách huấn luyện, CT-SFT khác Standard SFT thế nào về EM và F1?
3. **RQ3 · Hành vi chọn.** CT-SFT liên hệ thế nào với chọn thiếu, chọn thừa, chọn nhiều bằng chứng và từ chối?
4. **RQ4 · Chuyển miền.** Lợi ích trên TempReason L2 có xuất hiện trên ValidMem khi phân bố và cấu trúc đầu vào thay đổi không?

## Quy trình và đóng góp kỹ thuật

**Luồng xử lý.** Dữ liệu gốc → kiểm tra split và ánh xạ gold → xáo trộn ứng viên và gán ID → tạo dữ liệu train → SFT với QLoRA → chọn checkpoint trên validation → sinh JSON → chấm theo tập ID → phân tích ghép cặp trên CPU.

**TempReason L2.** Tách các dòng fact theo mẫu thực thể và quan hệ của truy vấn. Giữ bản ghi có khoảng tháng hợp lệ, gồm hai đầu mút, và tập giá trị đang hoạt động khớp chính xác đáp án QA, không có đáp án lặp gây mơ hồ. Có 5.384/5.397 dòng test vượt qua ánh xạ. LLM chạy 1.000 ID đầu của hoán vị seed 42. Mốc 500 là tập con. Toàn bộ so sánh L2 ở đây dùng cùng 1.000 ID.

**ValidMem v1.1.** Dùng 466/466 case ngoài miền. Pool là hợp của gold và các nhóm mồi, loại trùng, xáo trộn và gán ID mới. Prompt chỉ nhận query, ID, text và các ngày được phép. Trường current_day, created_day và expires_day cấu trúc hóa thông tin vốn nằm trong câu chữ ở train. Không đưa nhãn mồi hoặc đáp án vào prompt.

**Hai điều kiện huấn luyện.** Mỗi phương pháp có 6.000 mẫu, chung 3.000 tình huống giả định dựng từ train L2. Standard bổ sung 3.000 biến thể đổi mồi và thứ tự, giữ dòng thời gian liên quan. CT bổ sung 1.500 TQP đổi thời điểm hỏi và giữ facts, cùng 1.500 CCP giữ truy vấn và hoán đổi hoặc dịch cửa sổ hiệu lực giữa các bản ghi. Tính lại toàn bộ ID, chỉ giữ cặp đổi tập gold. Chồng lấn vẫn cho phép nhiều ID. Thay thế chỉ áp dụng khi kịch bản quy định vai trò độc quyền.

**Qwen3-1.7B.** Mỗi adapter khởi tạo độc lập từ cùng revision. NF4 double quantization, FP16 trên T4, LoRA all-linear r=16, alpha=32, dropout 0,05. Loss chỉ tính JSON và EOS. Một seed 42, hai epoch, batch 2 × tích lũy 8, 750 cập nhật, LR đỉnh 0,0002, cosine. Mỗi epoch có 62.344 token tính loss. Tổng token đầu vào kèm đích mỗi epoch chênh 10 (2.122.158 và 2.122.148). Chọn giá trị lớn nhất của trung bình EM Original (5.509) và Challenge (1.000), hòa chọn sớm. Standard chọn bước 750, CT chọn 375. Ngân sách toàn lượt tương đương, số bước tại checkpoint được chọn khác nhau.

## Đánh giá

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

## Diễn giải theo câu hỏi nghiên cứu

**RQ1.** Markdown làm 997/1.000 và 463/466 output zero-shot không phải JSON thuần. Sau chuẩn hóa, EM đạt 20,30% và 30,90%. Còn một JSON thiếu và một ID lặp trên L2. Hai adapter đạt 100% hợp lệ ở cả hai tập và không đổi điểm. SFT đi cùng mức tăng EM sau khi kiểm soát lỗi bọc JSON. Không thể quy toàn bộ chênh lệch strict cho năng lực suy luận.

**RQ2.** Trên L2, CT đúng thêm 26 câu, EM +2,60 điểm phần trăm, CI 95% [+0,50, +4,70], McNemar chính xác hai phía p=0,0221. F1 +0,61 điểm, CI [−1,05, +2,26]. Bootstrap ghép cặp theo dòng, 50.000 lần, seed 42. Các khoảng này đo biến động khi lấy lại mẫu đánh giá với hai adapter cố định. Chỉ có một lần huấn luyện mỗi phương pháp.

**RQ3.** Trên L2, số câu có ID thừa giảm 53 → 10 nhưng số câu thiếu ID tăng 99 → 112. Với 856 câu đơn, EM tăng 89,49% → 93,69%. Với 144 câu đa bằng chứng, EM giảm 62,50% → 55,56%. Trên 69 case ValidMem cần tập rỗng, zero-shot chuẩn hóa đúng 13, Standard đúng 3, CT đúng 2.

**RQ4.** ValidMem có 37 câu chỉ CT đúng và 33 câu chỉ Standard đúng. Δ EM +0,86 điểm, CI [−2,58, +4,29], p=0,7202. F1 giảm 5,97 điểm, CI [−8,80, −3,22]. Recency đạt 48,93% EM, cao hơn cả hai adapter. Chưa có bằng chứng CT chuyển giao tốt hơn.

## Giới hạn, kết luận và hướng phát triển

Cả hai phương pháp đạt 99,9–100% EM trên Challenge. Bộ sinh có chung cấu trúc với train và dùng nguồn Original Validation. Challenge ít phân biệt checkpoint, không phải test độc lập. Train chỉ có 3–8 ứng viên và tối đa hai ID gold. Sự khác biệt schema, ngôn ngữ và phân bố có thể liên quan tới lỗi ngoài miền. Chưa có kiểm soát riêng để chứng minh quan hệ nhân quả.

Không huấn luyện Paraphrase SFT, chưa ablation riêng TQP/CCP, chưa chạy nhiều seed hoặc toàn bộ L2 bằng LLM. Không tuyên bố vượt mọi baseline. Kết luận được hỗ trợ là CT tăng EM trong miền chủ yếu ở câu đơn và còn yếu khi cần chọn đủ hoặc từ chối. Hướng tiếp theo là kiểm tra nhiều seed, tách TQP/CCP, thay họ template và đánh giá thêm tình huống nhiều gold và gold rỗng trên tập phát triển độc lập.

## Đọc và tái lập

- [Định hướng chính thức](docs/FINAL_PROJECT_BRIEF.md) · [Notebook 07 đã chạy](notebooks/07_final_analysis.ipynb) · [Kết quả và hỏi đáp](outputs/final_analysis_v1.1/final_findings.md) · [Xác minh](outputs/final_analysis_v1.1/verification_report.md).
- [Audit gốc](docs/PHASE_4_FINAL_AUDIT_REPORT.md) và [protocol](docs/EXPERIMENT_PROTOCOL.md) phản ánh lịch sử. Tên và bốn RQ hiện tại được định hình sau thực nghiệm.
- [Notebook train đã chạy](outputs/phase3/Colab_Phase3_T4.ipynb) · [Logs và checkpoint metadata](outputs/phase3/ct-sft-phase3/) · [Notebook đánh giá đã chạy](outputs/phase4/Colab_Phase4_Evaluation.ipynb) · [Kết quả gốc](outputs/phase4/ct-sft-phase4/). Notebook 01–06 và hai template Colab giữ trạng thái lịch sử. Notebook 07 là điểm vào hiện hành.
- [Mã phân tích](src/posthoc_analysis.py), [kiểm thử](tests/test_posthoc_analysis.py), [bảng](outputs/final_analysis_v1.1/tables/), [hình](outputs/final_analysis_v1.1/figures/) và [dấu vân tay dữ liệu](outputs/final_analysis_v1.1/artifact_manifest.json).

**Phân tích CPU.** Từ thư mục gốc, dùng Python 3.11 và môi trường đã cài theo requirements.txt. Cần data/processed, data/augmented, outputs/phase4_local/cpu và các run Phase 3–4 đúng checksum. Không cần tải trọng số để chấm lại. Khi thiếu file, khôi phục từ bản bàn giao riêng. Bản Git chỉ chứa một phần dữ liệu. Lệnh verify toàn bộ checksum cần đủ bản lưu local.

~~~bash
source .venv/bin/activate
python -m src.posthoc_analysis
python -m pytest tests -q -p no:cacheprovider
python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=1800 notebooks/07_final_analysis.ipynb
~~~

**Tái lập inference** cần model revision, selected adapters và môi trường GPU tương thích theo [runbook](docs/PHASE_4_RUNBOOK.md). **Tái lập training** còn cần dữ liệu đúng revision, mapping, generator, manifests, cấu hình và môi trường gốc. Xem [Phase 2](docs/PHASE_2_REPORT.md) và [lock training](outputs/phase3/ct-sft-phase3/locked.json). Tách thư mục chạy mới để không ghi đè bản lưu. Không cam kết tái tạo bit-exact từ Git.

## Nguồn

[TempReason L2](https://huggingface.co/datasets/tonytan48/TempReason) · [Towards Benchmarking and Improving the Temporal Reasoning Capability of Large Language Models](https://aclanthology.org/2023.acl-long.828/) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). [ValidMem v1.1](https://huggingface.co/datasets/Zhou11Alex/ValidMem) · Validity Is Not Visibility · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dữ liệu được ánh xạ sang ID trung tính, xáo trộn theo từng case. Xem [revision và nguồn](data/dataset_info.json) và [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
