# XAUUSD AI Trading

Nghiên cứu và công cụ tín hiệu cho vàng (XAUUSD): dữ liệu Dukascopy, đặc trưng phân tích kỹ thuật lấy từ các tài liệu
(MSNR, SNR Malaysia, ICT, CRT & TS, LIT, MMXM, Wyckoff, Flipper's Model, Dow), dữ liệu vĩ mô, lịch sự kiện và tin tức (GDELT),
model LightGBM kiểm tra walk-forward theo năm.

## Kết quả chính (chi tiết: `reports/RESULTS.md`, nhật ký: `WORKLOG.md`)
- **Đoán hướng giá:** không tốt hơn ngẫu nhiên ở mọi khung (balanced accuracy ~0.50).
- **Đoán lúc sắp chạy mạnh (≥ 2.5 ATR):** có tín hiệu ổn định. AUC M15 0.77, H1 0.73, H2 0.62, H4 0.60, D1 0.63.
- **Hệ thống lệnh 1:2:** hướng theo cấu trúc + EMA50 khung D1, vào khi có BOS/CHoCH nhỏ cùng hướng, SL 3 ATR, TP 2R,
  bỏ lệnh khi thị trường lặng. H4 2018–2026: ~29 lệnh/năm, +0.235R/lệnh, 8/9 năm có lời, sụt tối đa ~6.4R.
  Đây là kết quả kiểm tra quá khứ, không phải lời khuyên đầu tư.

## Cài đặt
```bash
uv venv --python 3.10 .venv && uv pip install -r requirements.txt
```
Dữ liệu (`data/`) không nằm trong repo. Tải lại:
```bash
PYTHONPATH=src .venv/bin/python -m xau.dukascopy --tf H1            # nến H1 2012 → nay
scripts/download_m1_slow.sh 2016-01-01                              # nến M1 (chậm, tránh bị chặn)
PYTHONPATH=src .venv/bin/python -m xau.macro                        # FRED, FOMC, GDELT
PYTHONPATH=src .venv/bin/python -m xau.dataset --tf M15 H1 H2 H4 D1 --rebuild-bars
PYTHONPATH=src .venv/bin/python -m xau.live fit                     # model cuối
```

## Dùng hằng ngày
- `nohup scripts/signal_loop.sh > logs/signal_loop.log 2>&1 &`: mỗi giờ cập nhật dữ liệu, ghi `reports/signals.md`,
  vẽ `reports/charts/signal_*.png`, gửi Telegram khi có lệnh mới / lệnh đóng / khung chuyển sang NÓNG.
- Telegram: tạo file `telegram.env` (không đưa lên git) với `TELEGRAM_TOKEN=...`, nhắn bot rồi chạy
  `PYTHONPATH=src .venv/bin/python -m xau.telegram setup`.
- TradingView: `tradingview/xau_trend_system.pine`, hướng dẫn trong `tradingview/HUONG_DAN.md`.

## Cấu trúc
| Thư mục / file | Nội dung |
|---|---|
| `src/xau/dukascopy.py`, `bars.py`, `macro.py` | tải dữ liệu, dựng nến (quy ước MT5), vĩ mô / tin tức |
| `src/xau/features.py`, `ltf.py` | đặc trưng PTKT theo tài liệu (xem `docs/METHODOLOGY.md`) |
| `src/xau/labels.py`, `train.py`, `train_move.py` | nhãn, model hướng, model nhịp mạnh |
| `src/xau/train_rr.py`, `train_meta.py`, `trend_rules.py`, `system_h4.py`, `robust_h4.py` | lệnh 1:2, meta-labeling, hệ thống theo xu hướng, kiểm tra độ bền |
| `src/xau/live.py`, `signals.py`, `telegram.py`, `move_proxy.py` | chạy thực tế, tín hiệu, Telegram, bản rút gọn cho TradingView |
| `tests/test_no_lookahead.py` | kiểm tra đặc trưng không nhìn trước tương lai |
