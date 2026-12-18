# Cài indicator lên TradingView

1. Mở TradingView, chọn mã **XAUUSD** (nên dùng OANDA:XAUUSD hoặc mã của sàn bạn giao dịch), khung **4h** (hoặc 1h, 2h, 1D).
2. Bấm **Pine Editor** ở dưới đáy màn hình.
3. Xoá hết nội dung mẫu, dán toàn bộ nội dung file `xau_trend_system.pine`.
4. Bấm **Save** (đặt tên tuỳ ý), rồi bấm **Add to chart**.
5. Trên chart sẽ hiện:
   - nền xanh = xu hướng D1 tăng (chỉ mua), nền đỏ = giảm (chỉ bán) (trên chart D1 thì xét theo W1);
   - nhãn MUA/BÁN kèm giá vào, SL, TP; đường xám = giá vào, đỏ đứt = SL, xanh đứt = TP;
   - nhãn khi đóng lệnh (SL / TP / hết giờ, kèm số R);
   - bảng thống kê góc phải trên (số lệnh, % chạm TP, tổng R đã trừ spread, sụt vốn tối đa).

## Bật cảnh báo về điện thoại
1. Cài app TradingView trên điện thoại, đăng nhập cùng tài khoản.
2. Trên máy tính, bấm biểu tượng đồng hồ báo thức (**Alert**) → Condition: chọn **XAU 1:2** → chọn
   **"Any alert() function call"** (cảnh báo này có sẵn giá vào, SL, TP trong nội dung).
3. Tick **Notify on app** (và Popup / Email nếu muốn) → **Create**.
4. Mỗi khung (1h, 2h, 4h, 1D) cần tạo một cảnh báo riêng, khi đang mở chart khung đó.

## Lưu ý
- Tín hiệu chỉ chốt khi nến **đóng**; trong lúc nến đang chạy, nhãn có thể hiện rồi mất.
- Bản TradingView không có bộ lọc "thị trường lặng" của model máy học (cần chạy Python trên máy). Kiểm tra quá khứ trên H4 2018–2026:
  không lọc +0.21R/lệnh, có lọc +0.235R/lệnh, nên khác biệt nhỏ.
- Dữ liệu sàn trên TradingView khác Dukascopy một chút và giờ đóng nến D1 tuỳ sàn, nên vài tín hiệu có thể lệch 1 nến so với `reports/signals.md`.
  Kiểm tra trên Python cho thấy cách lấy D1 kiểu TradingView gần như không đổi kết quả (H4: 290 lệnh, +0.209R so với 291 lệnh, +0.213R).
- Đây là kết quả kiểm tra quá khứ, không phải lời khuyên đầu tư. Nên chạy trên tài khoản demo trước.
