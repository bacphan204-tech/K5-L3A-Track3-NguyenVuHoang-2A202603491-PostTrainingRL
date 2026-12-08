# Báo cáo Day 22

## 1. Môi trường

[Fork Day 22](https://github.com/bacphan204-tech/K5-L3A-Track3-NguyenVuHoang-2A202603491-PostTrainingRL) · Commit mã dùng để chạy: `7afdfca`. Commit khóa đánh giá: `28ab18d`.

Kiểm tra CPU chạy trên Windows với Python 3.13.3, pytest 8.4.2 và PyYAML 6.0.3 (`results/preflight.json`). Run dùng một Tesla T4 trên Kaggle, FP16, Python 3.13.16, PyTorch 2.11.0+cu130 và TRL 1.19.0. Cả GRPO và DAPO train 60 bước từ cùng revision Qwen3.5-2B. Cấu hình và phiên bản được ghi trong `results/own/manifest.json`.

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

| Profile | Bước | Nhóm zero-std | Completion bị cắt | Entropy | Token bị clip |
|---|---:|---:|---:|---:|---:|
| GRPO | 10 | 50,00% | 0,00% | 0,1102 | 1,16% |
| GRPO | 30 | 50,00% | 0,00% | 0,1493 | 0,37% |
| GRPO | 60 | 100,00% | 0,00% | 0,0372 | 0,00% |
| DAPO | 10 | 50,00% | 0,00% | 0,1693 | 1,47% |
| DAPO | 30 | 80,56% | 0,00% | 0,1222 | 0,00% |
| DAPO | 60 | 100,00% | 0,00% | 0,1076 | 0,00% |

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` tại các bước ghi trong bảng. Cột completion bị cắt đo việc chạm giới hạn sinh, còn cột token bị clip đo tỷ lệ xác suất bị chặn trong objective. Trace chấm lại khớp cả nhóm có tín hiệu và nhóm đồng điểm ở bước 9. Ví dụ GRPO có `restock-0222` và `pack_damage-0116`, DAPO có `restock-0200` và `restock-0205` (`results/trace.json`).

Trung bình 60 dòng log, zero-std là **55,00% GRPO** và **58,80% DAPO**, cao hơn dự đoán lúc chọn dữ liệu (42,27% và 2,77%). Dự đoán dùng xác suất đúng của model gốc, còn log dùng reward của policy đang cập nhật. Nhìn vào manifest, DAPO sinh 241 nhóm qua 78 vòng để đủ 30 batch, giữ 78 nhóm có tín hiệu và bù 42 nhóm đồng điểm. Mỗi profile tái sử dụng rollout ở 30 trong 60 bước. Lần update thứ hai dùng rollout cũ với log-prob của policy đã cập nhật, nên clipping mới có thể tác động rõ.

Trên các rollout đã ghi, điểm đúng trung bình là 0,8771 trên 960 mẫu GRPO và 0,9175 trên 1.928 mẫu DAPO. Điểm định dạng lần lượt là 0,0992 và 0,0996 trên tối đa 0,1. Phạt độ dài trung bình của DAPO là −0,00143 trên cùng 1.928 mẫu. Các số này mô tả rollout của từng trainer, với dữ liệu và cách chọn nhóm riêng. Thời gian train là 16 phút 52 giây cho GRPO và 25 phút 39 giây cho DAPO (`results/own/*_rollouts.jsonl`, `results/own/manifest.json`).

## 4. Đánh giá và quyết định


### Dev và ngưỡng

| Checkpoint | pass@1 | pass@4 | Đạt định dạng C1 |
|---|---:|---:|---:|
| Base | 55,47% | 81,25% | 99,38% |
| GRPO | 97,97% | 100,00% | 99,50% |
| DAPO | 99,38% | 100,00% | 99,88% |

Nguồn: `results/dev.json`, 160 bài với bốn mẫu thường và một mẫu greedy cho mỗi checkpoint. GRPO và DAPO tăng lần lượt 42,50 và 43,91 điểm phần trăm pass@1. Cận dưới CI 95% so với base là +37,97 và +39,53 điểm. Cả hai tăng 18,75 điểm pass@4. Cả bốn họ dev đều tăng pass@1 với hai checkpoint.

Trước khi sinh held-out, dùng các mức tăng trên dev để chọn yêu cầu cải thiện tối thiểu +10 điểm pass@1, cận dưới CI lớn hơn +5 điểm và +5 điểm pass@4. Giữ tỉ lệ định dạng tối thiểu 99%, gần với 99,38% của base trên dev, và giới hạn mức giảm pass@1 ở từng họ là 3 điểm phần trăm. Năm ngưỡng được lưu trong `ACCEPTANCE.yaml` và khóa bằng `results/protocol.json` tại `28ab18d`.

### Held-out

| Checkpoint | pass@1 | pass@4 | Đúng greedy | Đúng định dạng C1 | Chênh lệch pass@1 so với base (CI 95%) |
|---|---:|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 56,00% | 99,60% | Mốc so sánh |
| GRPO | 96,75% | 99,50% | 99,00% | 99,70% | +43,50 điểm phần trăm [+39,63; +47,25] |
| DAPO | 96,63% | 100,00% | 99,00% | 99,40% | +43,38 điểm phần trăm [+39,50; +47,13] |

Nguồn: `results/metrics.json`, 200 bài held-out, 100 bài mỗi họ, 800 mẫu thường và 200 mẫu greedy cho từng checkpoint. Pass@1 và pass@4 dùng bốn mẫu thường mỗi bài. Tỉ lệ đạt C1 dùng cả 1.000 completion mỗi checkpoint.

**Quyết định: nhận GRPO (`ACCEPT_GRPO`).** Cả hai checkpoint qua đủ năm điều kiện. So với base, pass@1 của GRPO tăng từ 36,00% lên 96,25% ở two_channels và từ 70,50% lên 97,25% ở two_sites. DAPO đạt lần lượt 98,00% và 95,25%. Quy tắc đã khóa chọn mức tăng pass@1 lớn hơn khi cả hai cùng qua. Khoảng CI 95% của DAPO trừ GRPO là [−1,75; +1,38] điểm phần trăm và chứa 0, nên kết quả hiện tại chưa phân biệt rõ hai checkpoint. CI lấy mẫu lại trên hai họ có sẵn, và so sánh đồng thời thay đổi dữ liệu, loss, clip, mask và reward.

Ví dụ `two_sites-0000`, mẫu 0: base tính 364 × 21 thành 4.082 nên ra 10.222. GRPO tính tích đó thành 7.644 và cộng 6.140 để ra đúng 13.784. Cả hai completion đều có dòng đáp số đúng định dạng. Nguồn: `results/own/heldout.jsonl`. Commit `fe3c51e` chứa kết quả sau commit khóa `28ab18d`.

## 5. Reward hacking

Trong 40 ca có nhãn âm của `data/hack_bank.jsonl`, verifier yếu chấm nhầm 25 ca (**62,5%**) và C1 chấm nhầm 0 ca (**0%**). Mẫu số gồm cả ca sai thông thường. Trên held-out của DAPO, score inflation là **0,00 điểm phần trăm ở two_channels** và **+0,50 điểm phần trăm ở two_sites**. Mỗi họ có 400 completion thường từ 100 bài. Hai mẫu tạo ra chênh lệch ở two_sites là mẫu 0 của `two_sites-0032` (thiếu dòng đáp số) và `two_sites-0072` (thêm đơn vị sau số). Nguồn: `results/hacking.json` và `results/own/heldout.jsonl`.

Ca mới trong `student_tests/test_reward_regression.py` thêm ký tự vô hình U+200B ngay sau `12` ở dòng cuối. Khi hiển thị, dòng trông giống một câu trả lời hợp lệ. Verifier yếu lấy cụm chữ số cuối và chấm 1.0, còn C1 yêu cầu cả dòng khớp định dạng nên chấm 0.0. Cách vá verifier yếu là buộc khớp toàn bộ dòng đáp số bằng mẫu C1 và giữ nguyên ký tự khi đối chiếu. Câu `Tính được 7 + 5.\nĐáp số: 12` vẫn nhận 1.0 khi hoàn thành đầy đủ. Các trường hợp hợp lệ cũng được kiểm tra trong `tests/test_cp2_verifiers.py`.

## 6. Bonus

Không làm bonus.
