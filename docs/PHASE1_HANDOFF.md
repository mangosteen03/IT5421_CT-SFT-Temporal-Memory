# Bàn giao Phase 1

**PHASE 1 PARTIALLY COMPLETE — GPU PENDING / HUMAN REVIEW PENDING**

Đã chạy notebook 01–03 với năm baseline CPU. Đã kiểm tra lại SHA-256, cùng thứ tự 500 ID validation cho từng baseline và không có lỗi thực thi trong ba notebook. 29 kiểm thử đạt. Không chạy training hoặc đánh giá hiệu năng trên test.

TempReason giữ 15.974/16.017 train, 5.509/5.521 validation và 5.384/5.397 test. Loại 19 lỗi parse, 36 trường hợp mơ hồ, 13 trường hợp thiếu bằng chứng khớp. ValidMem khớp proposal, tất cả tham chiếu hợp lệ. Xem dữ liệu chi tiết trong outputs/results và data/dataset_info.json.

Rule-based đạt EM 61,2%. Cả 194 lỗi đều thiếu evidence sau lọc BM25, gồm 160 lần trả rỗng. Kiểm tra hậu nghiệm chỉ xét khoảng thời gian trên toàn bộ candidates đạt 500/500. Phép này chia sẻ quy ước với bộ dựng nhãn. Không suy ra accuracy của nhãn hay ưu thế của CT-SFT. Trong 500 mẫu có 96 mẫu đa evidence và 65 mẫu sát biên. Chưa thể đánh giá abstention trên gold rỗng.

Lần thử Qwen3-1.7B FP16 MPS trên Apple M1 8 GB đã nạp hai shard. Áp lực bộ nhớ khiến ổ đĩa còn khoảng 557 MiB. Đã dừng tiến trình sau gần 3 phút khi chưa sinh xong warm-up và xóa hai shard tạm. Không có dự đoán hợp lệ để báo cáo. Tokenizer và non-thinking template hoạt động trên 500 input, dài 221–2.825 token. Giữ đủ context khi chạy CUDA theo README.

**NO-GO cho training.** Hai việc ưu tiên là duyệt file evidence_mapping_audit.csv và chạy zero-shot trên manifest đã khóa. Đánh giá riêng các quyết định loại mẫu, ghi nhận lỗi hệ thống, kiểm tra ngưỡng 98% và ảnh hưởng của biên tháng. Sau đó mới cân nhắc TQP đổi mốc qua biên, CCP thay khoảng và kiểm tra khả năng khái quát sang cập nhật, hết hạn và nhãn rỗng. Giữ nguyên official test.

## Phase 1.1 follow-up

See [the verification report](PHASE1_1_VERIFICATION.md) for the replay, random review sample, GPU workflow and post-hoc extension. The Phase 1 figures and CPU results remain historical artifacts. The current acceptance gate uses a separate random sample.
