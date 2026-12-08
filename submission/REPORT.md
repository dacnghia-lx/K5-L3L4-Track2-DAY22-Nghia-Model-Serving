# Lab 22 · Phục vụ Trợ lý Vận hành LogiX-VN

Nguyễn Đắc Tuấn Nghĩa · MSSV 2A202603442 · Nhóm một thành viên

## Giả thuyết và tiêu chí ghi trước khi đo

Em dự đoán A giữ được phần system và 18 tool trong cache sau lượt đầu. Với B, token thời gian thay đổi ở gần đầu prompt nên cả hai mức reuse sẽ phải tính lại gần hết prefix. Em kỳ vọng A có TTFT trung vị thấp hơn cả hai biến thể B.

Em chọn SLO TTFT p95 ≤ 2 giây và ITL ≤ 100 ms. Em sẽ chọn quant qua cả hai cửa bắt buộc, rồi chọn số slot có rate ổn định cao nhất còn đạt SLO trên quant đó.

Máy đo dùng Intel Core i5-1235U, RAM hệ điều hành nhận khoảng 15 GiB, GPU tích hợp Intel Iris Xe (ADL GT2), backend Vulkan với Mesa 26.3.1. Các phép đo chạy lần lượt trên Linux 7.3.6-1-cachyos, Python 3.14.10, llama.cpp b12977 (1579b0254). Dấu thời gian của từng phép đo nằm trong trường `created` của file JSON, múi giờ +07.

Em chọn Vulkan sau khi thử Q8_0 trên CPU. Với một slot đã nóng và một request chạy riêng, CPU mất 6,13 s mới trả token đầu và 12,33 s để trả hết 32 token. Đây là một lần thăm dò. [Số đo CPU](../results/cpu_probe.json)

## 1 · KV calculator

Ở mỗi lớp attention, một token lưu một vector K và một vector V cho mỗi KV head. Với f16, số byte/token bằng 2 × số lớp × số KV head × chiều head × 2 byte. Cả năm config có 8 KV head, mỗi head có 128 phần tử.

| Model | Số lớp | Byte/token f16 | MiB ở 4.096 token |
|---|---:|---:|---:|
| Qwen3-0.6B | 28 | 114688 | 448 |
| Qwen3-1.7B | 28 | 114688 | 448 |
| Qwen3-4B | 36 | 147456 | 576 |
| Qwen3-8B | 36 | 147456 | 576 |
| Qwen3-14B | 40 | 163840 | 640 |

| Kiểu KV trên 0.6B | Số cell server cấp | Tính (MiB) | Server (MiB) | Lệch (%) |
|---|---:|---:|---:|---:|
| f16 | 4096 | 448,00 | 448,00 | 0,00 |
| q8_0 | 4096 | 238,00 | 238,00 | 0,00 |

KV q8_0 dùng 34 byte cho mỗi khối 32 phần tử, gồm 32 giá trị 8 bit và một hệ số 2 byte. Phép đối chiếu chỉ tính bộ đệm K/V, ở cùng số cell với server. Công thức trên áp dụng cho các lớp attention đầy đủ trong năm config Qwen3.

## 3 · Quant ladder và gate

Em lượng tử hóa cùng một file BF16 thành Q4_K_M và Q8_0. Cửa 1 so với logits BF16 trên 8 chunk × 512 token của văn bản LogiX. Ngưỡng đã ghi trước gồm mean KLD ≤ 0,05 và same-top ≥ 90%. Cửa 3 cho phép giảm tối đa 5 điểm phần trăm so với Q8_0, tức nhiều nhất một câu đúng trong 30 câu. Mỗi bản trả lời cùng bộ câu ở temperature 0.

| File GGUF | GiB | pp512 (token/s) | tg128 (token/s) | Mean KLD | Same-top (%) | PPL quant/base | Đúng/30 | Cửa 1 / cửa 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M.gguf | 0,37 | 820,9 ± 84,8 | 44,6 ± 1,8 | 0,05721 | 85,20 | 1,0407 | 16/30 | trượt / trượt |
| Qwen3-0.6B-Q8_0.gguf | 0,60 | 790,4 ± 0,7 | 27,3 ± 0,1 | 0,00143 | 97,21 | 1,0002 | 20/30 | qua / qua |

Trung bình qua 3 lượt llama-bench, chuyển từ Q8_0 sang Q4_K_M làm tốc độ prefill tăng 3,9% và tốc độ decode tăng 63,7%. Dấu ± trong bảng là độ lệch chuẩn giữa các lượt. Điểm nghiệp vụ của Q4_K_M chênh -13,3 điểm phần trăm so với Q8_0.

Q4_K_M trượt cả hai cửa. Chênh lệch pp512 nhỏ hơn độ lệch chuẩn của Q4_K_M qua ba lần đo, nên dữ liệu chủ yếu cho thấy lợi thế ở decode. Q8_0 qua gate nhưng còn sai 10/30 câu, trong đó có cả ba câu về xe quá tải. Em chỉ đề xuất cấu hình này cho workload thử nghiệm.

![Kết quả quant](../results/quant.svg)

