# 🟡 XAUUSD AI Trading

> Dùng máy học và kiến thức phân tích kỹ thuật (MSNR, ICT, Wyckoff, CRT, LIT, Flipper's Model…) để tìm cách giao dịch vàng,
> kiểm tra trung thực trên dữ liệu 2012–2026, rồi gửi tín hiệu về **Telegram** và **TradingView**.

⚠️ **Đây là dự án nghiên cứu.** Mọi con số là kết quả kiểm tra trên dữ liệu quá khứ, không phải lời khuyên đầu tư.
Hãy chạy trên tài khoản **demo** vài tháng trước khi dùng tiền thật.

---

## 1. Dự án này làm được gì?

| Câu hỏi | Kết quả | Dùng được không? |
|---|---|---|
| AI có đoán được vàng **lên hay xuống** không? | Không. Mọi khung (M15 → D1) đều quanh 50%, như tung đồng xu. | ❌ |
| AI có đoán được **lúc nào giá sắp chạy mạnh** (≥ 2.5 ATR) không? | Có. Khi AI báo "NÓNG", giá chạy mạnh 79–88% số lần (H1, M15), lúc "lặng" chỉ 23–25%. | ✅ |
| Có cách vào lệnh **1:2 R:R** nào có lời không? | Có: **đánh theo xu hướng D1, vào lệnh ở H4**. ~29 lệnh/năm, +0.235R mỗi lệnh, 8/9 năm có lời (2018–2026). | ✅ (lời mỏng) |

Chi tiết từng thí nghiệm: [`reports/RESULTS.md`](reports/RESULTS.md). Nhật ký làm việc: [`WORKLOG.md`](WORKLOG.md).
Đặc trưng nào lấy từ tài liệu nào: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

---

## 2. Chiến lược đang dùng (đọc phần này là đủ để giao dịch)

```
1. Xem khung D1:   cấu trúc thị trường TĂNG và giá trên EMA50  → chỉ tìm lệnh MUA
                   cấu trúc thị trường GIẢM và giá dưới EMA50  → chỉ tìm lệnh BÁN
                   hai cái không cùng hướng                    → đứng ngoài
2. Xuống khung H4: chờ một BOS/CHoCH nhỏ cùng hướng với D1 → vào lệnh khi nến H4 đóng
3. Đặt lệnh:       SL = 3 × ATR(14) của H4,  TP = 2 × SL  (tỉ lệ 1:2)
4. Đóng lệnh:      chạm SL, chạm TP, hoặc sau 30 nến H4 (~5 ngày) thì đóng theo giá thị trường
5. Bộ lọc AI:      thị trường đang "lặng" → bỏ qua tín hiệu
```

**Điều cần biết trước khi dùng**
- Tỉ lệ chạm TP thấp (~17–20%), phần lớn lệnh đóng theo thời gian. Sẽ có **chuỗi thua dài**, sụt tối đa từng là ~6–8R.
- Với rủi ro 1% mỗi lệnh, kỳ vọng quá khứ khoảng +6% mỗi năm.
- Khung H1, H2, D1 cũng có lời từ 2018 nhưng **lỗ** giai đoạn 2013–2017. Chỉ H4 có lời ở cả hai giai đoạn.

![Đường vốn hệ thống H4](reports/charts/system_h4_equity.png)

---

## 3. Bắt đầu nhanh cho người mới

### Bước 1: Cài đặt (Ubuntu/Linux, làm một lần)
```bash
git clone https://github.com/binh705-engineer/xauusd-ai-trading.git
cd xauusd-ai-trading
pip install uv                      # trình quản lý Python nhanh
uv venv --python 3.10 .venv
uv pip install -r requirements.txt
```

### Bước 2: Chạy thử một lần
Model đã train sẵn nằm trong thư mục `models/`, **không cần tải dữ liệu lịch sử hay train lại**.
Lần chạy đầu công cụ tự tải nến cần thiết từ Dukascopy (miễn phí, khoảng 15–30 phút), các lần sau chỉ tải phần mới:
```bash
export PYTHONPATH=src
.venv/bin/python -m xau.live update     # tải dữ liệu mới nhất
.venv/bin/python -m xau.signals         # in bảng tín hiệu H1/H2/H4/D1, vẽ ảnh vào reports/charts/
```

### Bước 3: Nhận tín hiệu về Telegram
1. Trên Telegram, nhắn **@BotFather** → `/newbot` → nhận **token**.
2. Tạo file `telegram.env` trong thư mục dự án:
   ```
   TELEGRAM_TOKEN=dán_token_vào_đây
   HOT_TFS=H1,H2,H4,D1
   ```
3. Mở bot của bạn, bấm **Start**, rồi chạy: `.venv/bin/python -m xau.telegram setup` (sẽ nhận được tin thử).
4. Cho công cụ tự chạy mỗi giờ (cả sau khi tắt/bật máy), thêm vào lịch hẹn giờ của máy:
   ```bash
   (crontab -l 2>/dev/null; echo "3 * * * * \"$PWD/scripts/signal_once.sh\" >/dev/null 2>&1") | crontab -
   ```
   Bot sẽ gửi: 🟢/🔴 **lệnh mới** (giá vào, SL, TP, ảnh chart), **lệnh đóng**, 🔥 **khung chuyển sang NÓNG**.

### Bước 4: Xem trên TradingView
Mở Pine Editor, dán file [`tradingview/xau_trend_system.pine`](tradingview/xau_trend_system.pine), bấm *Add to chart*.
Hướng dẫn có hình: [`tradingview/HUONG_DAN.md`](tradingview/HUONG_DAN.md).

---

## 4. Đọc tín hiệu thế nào?

| Thấy gì | Nghĩa là |
|---|---|
| Nền **xanh** | Xu hướng D1 tăng → chỉ mua |
| Nền **đỏ** | Xu hướng D1 giảm → chỉ bán |
| Nhãn **MUA / BÁN** | Điểm vào lệnh, kèm SL và TP |
| Đường xám / đỏ đứt / xanh đứt | Giá vào / SL / TP |
| Ô **cam** dưới nến | Sắp chạy mạnh (NÓNG) |
| Ô **xám** dưới nến | Thị trường lặng |
| File `reports/signals.md` | Bảng tín hiệu mới nhất cho H1/H2/H4/D1 |
| Ảnh `reports/charts/signal_H4.png` | Chart H4 kèm các lệnh gần đây |

---

## 5. Dự án được làm như thế nào?

```
Dữ liệu Dukascopy (M1, H1) ──► nến M15/H1/H2/H4/D1/W1 (giờ MT5)
FRED, FOMC, NFP, GDELT ──────► đặc trưng vĩ mô, sự kiện, tin tức
Tài liệu PTKT (PDF) ─────────► ~300 đặc trưng: cấu trúc, SNR/OCL/QM, FVG, sweep, CRT, CSD, LIT, MMXM, Wyckoff, Flipper…
                                   │
                                   ▼
             LightGBM, kiểm tra walk-forward theo năm (train quá khứ → test năm sau)
                                   │
          ┌────────────────────────┼─────────────────────────┐
          ▼                        ▼                         ▼
   Đoán hướng: ❌          Đoán lúc chạy mạnh: ✅      Hệ thống 1:2 theo xu hướng: ✅
                                   └───────────┬─────────────┘
                                               ▼
                           Tín hiệu mỗi giờ → Telegram + TradingView
```

Những nguyên tắc để kết quả **trung thực**:
- Đặc trưng chỉ dùng dữ liệu đã có tại thời điểm đó (có test tự động `tests/test_no_lookahead.py`).
- Chọn cấu hình trên 2013–2017, kiểm tra trên 2018–2026 (dữ liệu chưa từng thấy).
- Luôn trừ spread, so sánh với cách đơn giản ("luôn mua") để biết lời là nhờ chiến lược hay nhờ vàng tăng.
