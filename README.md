# pathbalance-lab

Kiểm chứng số học chính xác (phân số `Fraction`, thư viện chuẩn thuần) các
con số trong abstract [arXiv:2612.44529](https://arxiv.org/abs/2612.44529)
— *PathBalance: Diagnosing Path-Load Imbalance in Dense Language Models*
(Dushyant Singh Chauhan, Nils Lukas; nộp 28/12/2026). Chỉ đọc abstract;
không tái lập thí nghiệm gốc. Mô hình đồ chơi ghi rõ là đồ chơi.

## Abstract công bố gì

- **Hiện tượng**: model dense không có router tường minh, nhưng fine-tune
  có thể dồn tính toán vào một tập nhỏ attention head, MLP neuron và chiều
  residual-stream ("path-load imbalance", đo bằng activation A, gradient
  pressure G, attribution C). Trên Intermediate Algebra, sau best
  checkpoint, **top 2% MLP neuron tăng thị phần attribution load từ 15%
  lên 72%**, top 2% chiều residual từ **15% lên 36%**. Residual-C exposure
  cao dự báo giữ đáp án đúng cũ kém hơn; **suppress train-hot MLP neuron
  làm accuracy rơi 32,7% → 1,5%**.
- **Phương pháp**: PathBalance — load-aware dropout cho full fine-tuning,
  đo tải trước mỗi update, mask top-2% đơn vị nóng, phần còn lại train
  cross-entropy, không đổi kiến trúc inference.
- **Kết quả**: trên **3 math benchmark × 5 model Qwen3/Qwen3.5**, hơn SFT
  **tối đa ("up to") 16 điểm phần trăm trên GSM8K và 50 điểm trên MATH**.
  Mask cùng số neuron chọn ngẫu nhiên không cho gain; phân tích
  matched-epoch cho thấy tải dịch từ neuron quá tải sang neuron lạnh.

Abstract không nêu: accuracy tuyệt đối SFT/PathBalance ở bất kỳ ô nào,
gain từng ô hay trung vị, benchmark thứ ba tên gì và gain bao nhiêu, hệ
số dự báo retention, cỡ mẫu/seed/khoảng tin cậy, hay chi phí đo tải mỗi
update.

## Phát hiện kiểm chứng (Fraction chính xác)

1. **Tập trung MLP là cực đoan theo từng đơn vị, không chỉ thị phần.**
   15% → 72% là hệ số đúng **24/5 = 4,8x** (+57 điểm). Mỗi neuron trong
   top 2% mang **36 lần** mức đồng đều (trước: 15/2 = 7,5 lần). Tỉ lệ
   tải mỗi neuron nóng / mỗi neuron lạnh nhảy **147/17 ≈ 8,65 → đúng
   126**, tức tăng **102/7 ≈ 14,57 lần** — con số abstract không nêu
   nhưng suy trực tiếp. 98% neuron còn lại chỉ giữ 28% tải.
2. **Residual tập trung nhẹ hơn MLP đúng một nửa theo hệ số.** 15% → 36%
   là **12/5 = 2,4x** (+21 điểm), mỗi chiều nóng 18 lần đồng đều, tỉ lệ
   nóng/lạnh 441/16 ≈ 27,6. Hai kênh bắt đầu cùng 15% nhưng kết thúc
   cách nhau 36 điểm — abstract không nói vì sao MLP dồn gấp đôi
   residual, và khẳng định retention gắn với residual-C (kênh nhẹ hơn),
   không kèm hệ số.
3. **Suppress là phép thử phá hủy gần như toàn bộ.** 32,7% → 1,5% mất
   31,2 điểm; phần còn lại đúng **5/109 ≈ 4,59%** của ban đầu, tức mất
   **104/109 ≈ 95,4%** tương đối. Điều này chứng minh neuron nóng *cần
   thiết* cho accuracy hiện tại, nhưng không tự nó chứng minh việc dồn
   tải là *có hại* — một hệ khỏe mạnh cũng sập khi gỡ 2% đơn vị mang 72%
   tải. Bằng chứng "có hại" phải đến từ gain khi mask lúc train, không
   phải từ suppress lúc đánh giá.
4. **"+50 điểm MATH" hàm ý baseline SFT rất thấp ở ô đạt max.** Tăng 50
   điểm phần trăm chỉ khả thi nếu SFT gốc **≤ 50%** ở ô đó; +16 GSM8K
   hàm ý SFT ≤ 84%. Tỉ lệ hai gain đúng **25/8 = 3,125**. Abstract không
   nêu baseline, nên không phân biệt được "PathBalance mạnh" với "SFT
   sập ở ô đó rồi PathBalance cứu" — hai câu chuyện rất khác nhau cho
   người áp dụng.
5. **"Up to" là max trên lưới 15 ô, không phải hiệu ứng điển hình.**
   3 benchmark × 5 model = 15 ô; abstract chỉ nêu max của 2 benchmark,
   benchmark thứ ba không tên/không số. Gain trung vị, số ô thắng/thua,
   và độ phân tán đều vắng. Đồ chơi sign-test: nếu cả 15 ô đều thắng,
   p = 1/32768; nếu chỉ 2 ô max được nêu là thắng, p = 1/4 — abstract
   không cho biết nằm ở đâu giữa hai cực đó. Cả 5 model đều họ
   Qwen3/Qwen3.5, nên tính tổng quát ngoài một họ model chưa được chạm.
6. **Đối chứng ngẫu nhiên là điểm mạnh thật, chi phí là điểm mù.**
   Mask cùng số neuron ngẫu nhiên không gain — đối chứng đúng để tách
   "mask 2%" khỏi "mask đúng 2% nóng". Nhưng đo tải *trước mỗi update*
   có chi phí tính toán không nêu; nếu đo tải đắt, gain accuracy phải
   trừ chi phí train tăng thêm, và abstract không cho số để trừ.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 -m benchmarks.run_benchmarks
```

## English summary

Exact-arithmetic audit of the PathBalance abstract (arXiv:2612.44529).
Top-2% MLP neurons go from 15% to 72% of attribution load (24/5 = 4.8x;
per-neuron hot/cold load ratio 147/17 -> exactly 126, a 102/7 ~ 14.6x
rise the abstract never states); residual dims go 15% -> 36% (12/5).
Suppressing train-hot neurons leaves exactly 5/109 ~ 4.6% of accuracy —
proof of necessity, not by itself of harm. The headline "+50 points on
MATH" implies an SFT baseline of at most 50% in that cell, and "up to"
is a maximum over a 3x5 = 15-cell grid with no median, no per-cell
gains, and an unnamed third benchmark. Toy models are labelled as toys;
the original experiments are not reproduced.
