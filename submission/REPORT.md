# Báo cáo Day 22

## 1. Môi trường

[Fork Day 22](https://github.com/bacphan204-tech/K5-L3A-Track3-NguyenVuHoang-2A202603491-PostTrainingRL) · Commit triển khai metrics: `7a3840d`.

Phần CPU chạy trên Windows với Python 3.13.3, pytest 8.4.2 và PyYAML 6.0.3. Preflight trả `CORE OK` (nguồn: `results/preflight.json`). Máy chỉ có Intel UHD Graphics và Colab từ chối cấp T4 vì hạn mức sử dụng. Phiên này chưa chạy GPU hay kiểm tra trực tiếp TRL. Notebook khai báo TRL 1.19.0 trong `requirements-gpu.txt`.

## 2. Dữ liệu và calibration

| Tập | Số bài | Phân bố | Zero-std dự đoán |
|---|---:|---|---:|
| Train GRPO | 240 | 4 họ, lần lượt 65, 60, 59, 56 bài cho pack_damage, restock, shortfall, three_batches | 42,27% |
| Train DAPO | 240 | 60 bài cho mỗi họ trong 4 họ trên | 2,77% |
| Dev | 160 | 40 bài cho mỗi họ dùng trong train | |
| Held-out | 200 | 100 bài two_channels và 100 bài two_sites | |

Với seed 22, mỗi bài DAPO được chọn có từ 1 đến 7 completion đúng trên 8 mẫu calibration. Cách lọc này ưu tiên bài mà model gốc có thể làm đúng hoặc sai qua các lần sinh. Ước lượng lấy trung bình xác suất toàn đúng hoặc toàn sai trên 240 bài mỗi tập, giả sử 8 lần sinh độc lập và dùng tỷ lệ đúng của model gốc. DAPO thấp hơn khoảng 39,50 điểm phần trăm theo cách tính này. Khi train, điểm định dạng, phạt độ dài và sự thay đổi của policy cũng có thể làm tỷ lệ zero-std quan sát được khác dự đoán.

Nguồn: `results/data/manifest.json`, `results/calibration.json` và `data/base_passrate.jsonl`.

## 3. Trace và metric train

**CHƯA ĐO** vì chưa có run GPU. Bốn cột cần đọc trong log của từng profile là `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy` và `clip_ratio/region_mean`. Cột thứ hai đếm completion bị cắt do chạm giới hạn token. Cột thứ tư đo token có tỷ lệ xác suất bị clip trong objective.

Cả hai profile dùng `num_iterations=2`. Một batch rollout phục vụ hai bước cập nhật. Ở bước thứ hai, log-prob của policy đã thay đổi sau bước đầu, nên tỷ lệ so với policy sinh rollout có thể lệch khỏi 1 và clipping có thể ảnh hưởng đến loss. Khi có log, cần đối chiếu tỷ lệ zero-std với calibration và xem điểm đúng, điểm định dạng và phạt độ dài theo từng thành phần để giải thích chênh lệch.

## 4. Đánh giá và quyết định

| Checkpoint | pass@1 | pass@4 | CI 95% của chênh lệch pass@1 so với base |
|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | Mốc so sánh |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Chưa có kết quả dev để chọn năm ngưỡng trong `ACCEPTANCE.yaml`. Chưa có quyết định thay model hay một ID lỗi từ run thật để phân tích. CI lấy mẫu lại theo ID trong từng họ, nên mô tả độ bất định trong hai họ held-out của bài. Nó không cho biết mức tổng quát hóa sang một họ thứ ba. GRPO và DAPO cũng thay đổi nhiều yếu tố cùng lúc, nên chênh lệch giữa hai checkpoint chỉ nói về hai cấu hình hoàn chỉnh.

## 5. Reward hacking

Trong 40 ca có nhãn âm của `data/hack_bank.jsonl`, verifier yếu chấm nhầm 25 ca (**62,5%**) và C1 chấm nhầm 0 ca (**0%**). Mẫu số gồm cả ca sai thông thường. **CHƯA ĐO** score inflation theo họ vì chưa có completion held-out của DAPO.

Ca mới trong `student_tests/test_reward_regression.py` thêm ký tự vô hình U+200B ngay sau `12` ở dòng cuối. Khi hiển thị, dòng trông giống một câu trả lời hợp lệ. Verifier yếu lấy cụm chữ số cuối và chấm 1.0, còn C1 yêu cầu cả dòng khớp định dạng nên chấm 0.0. Cách vá verifier yếu là buộc khớp toàn bộ dòng đáp số bằng mẫu C1 và giữ nguyên ký tự khi đối chiếu. Câu `Tính được 7 + 5.\nĐáp số: 12` vẫn nhận 1.0 khi hoàn thành đầy đủ. Các trường hợp hợp lệ cũng được kiểm tra trong `tests/test_cp2_verifiers.py`.

## 6. Bonus

Không làm bonus.
