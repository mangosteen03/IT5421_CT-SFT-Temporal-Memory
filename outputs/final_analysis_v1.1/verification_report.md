# Biên bản xác minh · Phân tích hậu nghiệm v1.1

## Môi trường và trạng thái đầu

Máy local macOS arm64, Python 3.11.5 trong .venv, NumPy 1.26.4, pandas 2.2.3, SciPy 1.17.1, Matplotlib 3.10.3, pytest 8.4.1, nbconvert 7.18.0. pip check không báo xung đột. Dùng CPU, backend Agg và chế độ offline, không nạp trọng số, không gọi inference hoặc huấn luyện.

Ban đầu nhánh main theo origin/main, commit 741d44555137e951422881bcf1fa741f413347ba, working tree sạch. [Manifest trước phân tích](artifact_manifest.json) chứa SHA-256 từng file theo đường dẫn tương đối. Khóa before_readme là dấu vân tay tài liệu trước khi viết lại. Bản cũ vẫn ở commit trên. Danh sách sha256 bao gồm 8.124 file có sẵn trong src, tests, configs, data, models, notebooks, docs, outputs và requirements. Không tính Git, môi trường ảo và cache hệ thống.

## Các lệnh chính

Chạy từ project root. Hai lệnh audit đọc artifacts gốc và in ra stdout. Lệnh phân tích và notebook ghi vào vùng mới dành riêng cho v1.1.

~~~bash
source .venv/bin/activate
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="" USE_TF=0 USE_FLAX=0
python -m pip check
python -m pytest tests -q -p no:cacheprovider
python outputs/phase4_audit/replay.py
python outputs/phase4_audit/checks.py
python -m pytest tests/test_posthoc_analysis.py -q -p no:cacheprovider
python -m src.posthoc_analysis
python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=1800 notebooks/07_final_analysis.ipynb
python -c 'from src.posthoc_analysis import verify; print(verify())'
git diff --check
~~~

## Kết quả

| Kiểm tra | Bằng chứng |
|---|---|
| Trước thay đổi | 106 passed, 14 cảnh báo deprecation của Matplotlib/Pyparsing |
| Hồi quy mới | 18 passed, gồm fence, sai cú pháp, ID thực, lỗi tập mẫu, gold, nhóm số lượng, từ chối và ghép cặp |
| Sau thay đổi | 124 passed, 14 cảnh báo, không có lỗi |
| Bảo toàn | 8.124/8.124 SHA-256 không đổi sau phân tích và dọn cache |
| Audit độc lập | Stdout replay.py và checks.py trước và sau khớp từng byte với [replay lịch sử](../phase4_audit/results.txt) và [bổ sung](../phase4_audit/checks.txt) |
| Notebook 07 | Kernel mới, 8/8 cell code có output và số thứ tự 1–8, 9 ảnh nội tuyến, không có exception |
| Tái chạy | 43 file sinh bởi CLI và notebook giống nhau theo SHA-256, gồm 22 bảng, 18 hình, 3 JSON |
| Kiểm tra đầu ra | 11 cặp CSV/Markdown có số hàng tương ứng, 9 PNG 300 DPI mở được, 9 SVG parse được. Đã xem tổng thể hình, kiểm mẫu số, tổng nhóm lỗi và liên kết tương đối trong tài liệu mới |

### Nguồn gốc và tính công bằng

- [Nguồn](../../data/dataset_info.json) có TempReason revision 1646dea364ac667dd6098646da7d6638de00cc71 và ValidMem 786d5cd9f18e65bff6172d81fcb7c9009350a400. Đã kiểm SHA-256 của file raw và processed theo các manifest cũ, không tải lại. Đã chạy hàm mapping trên 5.397 bản ghi test trong bộ nhớ. 5.384 dòng khớp ID nguồn qua reverse map. Loại từ lần chuẩn bị gốc gồm 6 mơ hồ, 2 lỗi parse và 5 không khớp đáp án.
- Kiểm tra code khóa tại phase2_provenance, Phase 3 locked.json và Phase 4 execution_lock.json, checksum checkpoint theo commit.json và log prefix. Xác nhận hai run có cùng spec, hai epoch, các checkpoint 750 và 375 đúng tiêu chí, số token loss đối chiếu tổng training log. [Bảng điều kiện](tables/conditions.md).
- Đối chiếu 4.398 bản ghi LLM với cache và strict scorer trước khi chuẩn hóa. So sánh 13 tệp CPU gốc trên toàn tập tương ứng, kiểm ID duy nhất, gold, thứ tự, raw và điểm. Lọc đúng prefix L2 sau khi xác nhận thứ tự và ID. Scorer lấy allowed IDs từ memories của từng mẫu. Chạy lại predictor CPU với public view và đối chiếu ID, kể cả kiểm riêng Latest non-future trên 5.384 mẫu. Các file prediction không nhúng prompt đầy đủ. Việc xác nhận tập ứng viên dựa trên dataset đã khóa, public view, code và run metadata. [Dấu vân tay ID, đầu vào và gold](tables/alignment.md).
- Cùng 10 phương pháp trên L2 và 9 trên ValidMem. Latest non-future chỉ hoạt động với L2. Điểm strict, thứ tự mẫu, nhãn và metadata gốc khớp. L2 Standard 856/1.000, CT 882/1.000, chênh 2,60 điểm, McNemar p = 0,0220827. Sau chuẩn hóa, zero-shot đúng 203/1.000 và 144/466. Standard và CT không có chuỗi bị đổi. Không thay parser strict.
- Đã kiểm tra các tỷ lệ nằm trong [0,1], tổng phân hoạch lỗi bằng n, số trường hợp từ chối đúng cộng không từ chối và invalid trên gold rỗng bằng số gold rỗng. CI là khoảng theo câu trên hai adapter cố định. [Số liệu ghép cặp](tables/paired.md) và [phân tích chi tiết](final_findings.md).

## Dọn dẹp và giới hạn tái lập

Đã đưa src/__pycache__, tests/__pycache__, .pytest_cache và các file .DS_Store ở root, outputs, outputs/logs ra thư mục tạm ngoài project sau khi xác nhận không được Git theo dõi. Không thay .gitignore vì đã loại trừ các cache, ZIP, checkpoint, batch, môi trường và secrets, đồng thời giữ file kết quả cần chia sẻ. Giữ nguyên toàn bộ notebook cũ, báo cáo lịch sử, logs, model, dữ liệu và requirements vì audit phụ thuộc vào chúng. Tên Beyond Recency trong hồ sơ cũ là tên lịch sử.

Không commit hoặc push. Phần mới nằm trong README, docs/FINAL_PROJECT_BRIEF.md, notebooks/07_final_analysis.ipynb, src/posthoc_analysis.py, tests/test_posthoc_analysis.py và thư mục này. [Hướng dẫn từ README](../../README.md) phân biệt tái lập phân tích với chạy inference và huấn luyện.

Kết quả được kiểm trên bản lưu local đầy đủ. Không xác nhận Git clone thuần có thể chạy hết các bước. Một số liên kết trong hồ sơ lịch sử trỏ tới file local đã ignore. Chưa kiểm tra tải lại từ mạng, chạy khác phiên bản Python, môi trường GPU mới, seed khác, ablation hoặc toàn bộ L2 bằng LLM. Phân tích mới không phải phép thử độc lập bổ sung trên dữ liệu mới.
