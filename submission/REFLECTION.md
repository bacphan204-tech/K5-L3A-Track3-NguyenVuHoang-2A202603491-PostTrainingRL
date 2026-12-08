# Phản tư Day 22

## 1. Khi nào cả nhóm không có tín hiệu?

Với p̂ = 0,95 và G = 8, xác suất toàn đúng hoặc toàn sai là 0,95⁸ + 0,05⁸ ≈ 66,34%, nếu tám lần sinh độc lập. Khi cả nhóm nhận cùng reward, mỗi reward bằng trung bình nhóm nên advantage của cả tám mẫu bằng 0. Với β = 0, nhóm đó không góp gradient qua objective được xét. **CHƯA ĐO** tỷ lệ tương ứng trong log train. Con số 66,34% là một ví dụ cho một mức p̂, còn `results/calibration.json` lấy trung bình theo từng bài trong tập.

## 2. Đúng hơn hay chỉ đúng định dạng hơn?

Một model có thể tăng điểm bằng cách đưa đáp án về đúng dòng C1 trong nhiều completion hơn. Để xem khả năng tính toán thay đổi thế nào, mình sẽ đếm số completion vừa đúng vừa qua C1 rồi chia cho số completion qua C1, tách riêng các ca bị cắt và dùng cùng tập ID cho ba checkpoint. Nên đọc tỷ lệ này cùng format rate, vì tập completion đủ điều kiện có thể đổi theo model. **CHƯA ĐO** các tỷ lệ từ run GPU.

## 3. Vì sao pass@1 và pass@4 có thể xếp hạng khác nhau?

Một checkpoint có thể rất ổn định trên nhóm bài dễ, trong khi checkpoint khác có xác suất thành công vừa phải trên nhiều bài hơn. Điểm trung bình của một lượt thử có thể nghiêng về checkpoint đầu, nhưng bốn lượt thử đem lại nhiều cơ hội hơn trên các bài mà checkpoint sau thỉnh thoảng làm được. Entropy cao có thể đi cùng nhiều cách giải, đồng thời cũng có thể đến từ các chuỗi sai. Cần đối chiếu với số lần đúng của từng ID. **CHƯA ĐO** xếp hạng và entropy trên run thật.

## 4. CI và cỡ mẫu

**CHƯA ĐO** CI 95% của DAPO − GRPO nên chưa biết khoảng có chứa 0 hay không. Với chênh lệch ghép cặp theo bài có độ lệch chuẩn s, xấp xỉ đơn giản cho 200 bài độc lập là SE ≈ s/√200. Nếu tạm giả định s = 0,50 thì SE khoảng 3,54 điểm phần trăm. Để khoảng 95% có nửa độ rộng 3 điểm phần trăm, cần khoảng 1.068 bài theo xấp xỉ chuẩn này. Nếu mục tiêu là phát hiện hiệu ứng 3 điểm phần trăm với kiểm định hai phía 5% và power 80%, cùng giả định đó cần khoảng 2.178 bài. Khi có dev, nên ước lượng phương sai chênh lệch ghép cặp theo họ và tính lại với tỷ trọng từng họ.

## 5. Kết luận được đến đâu khi nhiều thứ đổi cùng lúc?

So sánh chính cho biết gói GRPO hoặc DAPO nào phù hợp hơn theo tiêu chí đã định. Để kiểm riêng Clip-Higher, mình sẽ giữ seed, dữ liệu, reward, mask, số bước và cách sinh của GRPO, chỉ tăng cận clip trên từ 0,20 lên 0,28. Sau đó so pass@1 và độ thay đổi của clip ratio trên dev, tốt nhất lặp vài seed để thấy kết quả có ổn định hay không.

## 6. Dấu hiệu verifier yếu đang bị lợi dụng

Nếu reward train tăng nhưng pass@1 khi chấm lại bằng C1 đứng yên hoặc giảm, mình sẽ xem chênh lệch pass@1 giữa hai verifier trên cùng completion của từng họ. FPR của verifier yếu trên bộ ca âm là 25/40. Một chuỗi có thể tình cờ kết thúc bằng số được mong đợi trong mã phiếu hoặc một dòng sai hợp đồng, nên chỉ nhìn reward train dễ bỏ qua loại lỗi này.

## 7. Khi nào chọn RLVR, SFT hoặc DPO?

- **RLVR** hợp với bài tồn kho vì có số nguyên đích và hợp đồng đầu ra để chấm tự động ngay khi model sinh.
- **SFT** hợp nếu có nhiều ví dụ lời giải và định dạng mẫu từ người làm đúng, nhất là khi model gốc chưa quen dạng bài.
- **DPO** hợp khi có các cặp câu trả lời được người dùng hoặc người chấm ưu tiên, ví dụ hai lời giải đều đúng nhưng một lời giải ngắn và dễ kiểm tra hơn.

**Khai báo AI.** Dùng ChatGPT Codex để đọc đề, triển khai code, chạy bộ kiểm tra công khai và soạn bản nháp báo cáo. Các số liệu CPU được đối chiếu với manifest, calibration và kết quả chấm trực tiếp bộ ca âm.
