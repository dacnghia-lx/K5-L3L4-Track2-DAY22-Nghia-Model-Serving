# Lab 22 · Phục vụ Trợ lý Vận hành LogiX-VN

Nguyễn Đắc Tuấn Nghĩa · MSSV 2A202603442 · Nhóm một thành viên

## Giả thuyết và tiêu chí ghi trước khi đo

Em dự đoán A giữ được phần system và 18 tool trong cache sau lượt đầu. Với B, token thời gian thay đổi ở gần đầu prompt nên cả hai mức reuse sẽ phải tính lại gần hết prefix. Em kỳ vọng A có TTFT trung vị thấp hơn cả hai biến thể B.

Em chọn SLO TTFT p95 ≤ 2 giây và ITL ≤ 100 ms. Em sẽ chọn quant qua cả hai cửa bắt buộc, rồi chọn số slot có rate ổn định cao nhất còn đạt SLO trên quant đó.

Em đo trong đêm 8 sang 9/12/2026 trên Intel Core i5-1235U, RAM hệ điều hành nhận khoảng 15 GiB, GPU tích hợp Intel Iris Xe (ADL GT2), backend Vulkan với Mesa 26.3.1. Các phép đo chạy lần lượt trên Linux 7.3.6-1-cachyos, Python 3.14.10, llama.cpp b12977 (1579b0254). Dấu thời gian của bốn phép đo chính nằm trong trường `created` của file JSON, múi giờ +07.

## Khuyến nghị

Với prefix đã nóng, em chọn llama-server, **Qwen3-0.6B-Q8_0.gguf**, **4 slot**, bố cục A. Ở tải đến **0,10 req/s**, server trả token đầu trong 1,17 s ở p95. ITL p95 là 85,3 ms và goodput đạt 0,099 req/s. Đây là mức cao nhất đạt cả hai ngưỡng trong các mức đã thử.

Hai cấu hình 1 và 4 slot cùng đạt mức tải này. Em chọn theo goodput đo tại mức đó (1 slot đạt 0,094 req/s, 4 slot đạt 0,099 req/s). Với 20 request mỗi mức, thứ hạng này cần được đọc cùng chi phí bộ nhớ.

| Cấu hình | Giá trị |
|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf (qua cửa KLD và cửa tiếng Việt) |
| Số slot | 4 |
| KV f16 cấp cho cấu hình này | 1792 MiB cho 16.384 token context tổng |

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

## 2 · Thứ tự prompt

Em đo Qwen3-0.6B-Q4_K_M.gguf với một slot, 20 lượt mỗi biến thể sau một lượt làm nóng. Client đo TTFT qua streaming. Hai cột token lấy từ timings của server. Cả ba cột đều ghi trung vị.

| Bố cục | Cache reuse | TTFT (ms) | Token lấy từ cache | Token tính lại |
|---|---:|---:|---:|---:|
| A | 0 | 343 | 2990 | 42,5 |
| B | 0 | 8572 | 14 | 3.018,5 |
| B | 256 | 8317 | 14 | 3.018,5 |

Đưa thời gian lên đầu làm TTFT trung vị tăng 25,0 lần ở reuse 0. Bản B với reuse 256 vẫn tính lại 3.018,5 token. Điều này khớp dự đoán ban đầu. Ở b12977, token mới trong dấu thời gian làm gián đoạn prefix chung trước khi server tới khối tool.

![TTFT qua 20 lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Em lượng tử hóa cùng một file BF16 thành Q4_K_M và Q8_0. Cửa 1 so với logits BF16 trên 8 chunk × 512 token của văn bản LogiX. Ngưỡng đã ghi trước gồm mean KLD ≤ 0,05 và same-top ≥ 90%. Cửa 3 cho phép giảm tối đa 5 điểm phần trăm so với Q8_0, tức nhiều nhất một câu đúng trong 30 câu. Mỗi bản trả lời cùng bộ câu ở temperature 0.

| File GGUF | GiB | pp512 (token/s) | tg128 (token/s) | Mean KLD | Same-top (%) | PPL quant/base | Đúng/30 | Cửa 1 / cửa 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M.gguf | 0,37 | 820,9 ± 84,8 | 44,6 ± 1,8 | 0,05721 | 85,20 | 1,0407 | 16/30 | trượt / trượt |
| Qwen3-0.6B-Q8_0.gguf | 0,60 | 790,4 ± 0,7 | 27,3 ± 0,1 | 0,00143 | 97,21 | 1,0002 | 20/30 | qua / qua |

Trung bình qua 3 lượt llama-bench, chuyển từ Q8_0 sang Q4_K_M làm tốc độ prefill tăng 3,9% và tốc độ decode tăng 63,7%. Dấu ± trong bảng là độ lệch chuẩn giữa các lượt. Điểm nghiệp vụ của Q4_K_M thấp hơn 13,3 điểm phần trăm so với Q8_0.

Q4_K_M trượt cả hai cửa. Chênh lệch pp512 nhỏ hơn độ lệch chuẩn của Q4_K_M qua ba lần đo, nên dữ liệu chủ yếu cho thấy lợi thế ở decode. Q8_0 qua gate nhưng còn sai 10/30 câu, trong đó có cả ba câu về xe quá tải. Em chỉ đề xuất cấu hình này cho workload thử nghiệm.

![Kết quả quant](../results/quant.svg)

## 4 · Knee và độ trễ khi thêm slot

Em chạy sweep trên Qwen3-0.6B-Q8_0.gguf. Mỗi mức có 20 request với prefix chung và 32 token đầu ra bắt buộc. Client phát theo lịch open-loop với khoảng đến lấy mẫu từ phân phối mũ, seed 22, chuẩn hóa để request cuối đến tại n/rate. Mỗi cấu hình được làm nóng mọi slot và có 4.096 token context cho mỗi slot.

| Tải đến (req/s) | TTFT p95, 1 slot (s) | TTFT p95, 2 slot (s) | TTFT p95, 4 slot (s) |
|---:|---:|---:|---:|
| 0,10 | 1,89 | 2,16 | 1,17 |
| 0,18 | 2,79 | 3,33 | 2,92 |
| 0,25 | 2,81 | 2,87 | 3,39 |
| 0,33 | 3,50 | 5,65 | 26,91 † (5 lỗi) |
| 0,45 | 4,81 | — | — |
| 0,60 | 6,49 | — | — |

Dấu † chỉ mức mà hàng chờ mất ổn định theo tiêu chí của starter. Dấu gạch ngang biểu thị mức chưa chạy do đường đo đã chạm điều kiện dừng.

Starter xác định knee ở mức cao nhất liên tiếp có TTFT p95 ≤ 2 s, không lỗi và hàng chờ ổn định. Để chọn cấu hình, em còn yêu cầu p95 của ITL trung bình mỗi request ≤ 100 ms. Goodput đếm số request đạt cả hai ngưỡng riêng lẻ trong một giây.

| Slot | Knee theo starter (req/s) | Knee đạt cả hai ngưỡng (req/s) | ITL p50 / p95 tại knee đạt cả hai (ms) | Goodput tại knee đó (req/s) |
|---:|---:|---:|---:|---:|
| 1 | 0,10 | 0,10 | 46,6 / 49,5 | 0,094 |
| 2 | chưa đạt | chưa đạt | — | — |
| 4 | 0,10 | 0,10 | 53,9 / 85,3 | 0,099 |

Ở cùng tải 0,33 req/s, ITL p95 là 52,2 ms với 1 slot, 127,0 ms với 2 slot, 141,7 ms với 4 slot. Các giá trị này cho thấy chi phí decode khi nhiều request chia sẻ GPU.

![TTFT p95 theo tải đến](../results/sweep.svg)

## Giới hạn

Em dùng tier 0.6B để tự tính logits BF16 trong RAM khả dụng. Kết quả tốc độ và số slot chỉ áp dụng cho máy này, với prefix đã nóng. Khi cả 20 request thành công, p95 là quan sát thứ 19. Ở mức 0,33 req/s với 4 slot, p95 chỉ tính trên 15 request thành công. Năm lỗi đã loại mức tải này khỏi knee. Một seed và thời gian đo ngắn chưa đủ mô tả tải kéo dài hoặc nhiều người dùng có prefix riêng. Mỗi câu tiếng Việt tương ứng 3,33 điểm phần trăm. Gate đo độ suy giảm so với bản mốc trên dữ liệu tổng hợp. Cửa context dài 16k/32k chưa được kiểm tra.

## Tái lập

Để tạo logits BF16 như lần đo, chạy lệnh llama-perplexity dưới đây với bản CPU Linux x64 b12977. Sau đó dùng bản Vulkan Linux x64 cùng build cho bốn phép đo. Đặt `LLAMA_BIN_DIR` tới thư mục chứa bốn chương trình llama-server, llama-bench, llama-quantize và llama-perplexity. Chạy từ thư mục gốc của repo.

```bash
export LLAMA_BIN_DIR="$PWD/models/engine/llama-b12977"
python tools/get_models.py --tier smoke
"$LLAMA_BIN_DIR/llama-perplexity" -m models/Qwen3-0.6B-BF16.gguf -f data/logix/kld_text.txt -c 512 --chunks 8 --kl-divergence-base results/Qwen3-0.6B-BF16.kld
export LLAMA_BIN_DIR="$PWD/models/vulkan/llama-b12977"
q4=models/Qwen3-0.6B-Q4_K_M.gguf
q8=models/Qwen3-0.6B-Q8_0.gguf
python steps/1_kv.py --model "$q4" --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0
python steps/3_quant.py --models "$q4" "$q8" --kld-base results/Qwen3-0.6B-BF16.kld --repeats 3
python steps/2_prompt_order.py --model "$q4"
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --rates 0.1 0.18 0.25 0.33 0.45 0.6 0.8 1.1 1.5 2.0 --n 20
python verify.py
```
