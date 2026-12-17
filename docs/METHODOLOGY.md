# Phương pháp: từ tài liệu PTKT đến feature cho model

Mục tiêu là model **dự đoán xu hướng** XAUUSD trên khung H2, H4, D1, dựa trên các
dấu hiệu phân tích kỹ thuật trong tài liệu, thay vì đoán giá mù quáng.

## 1. Dữ liệu

| Nguồn | Nội dung | Ghi chú |
|---|---|---|
| Dukascopy datafeed | Nến M1 XAUUSD (BID), 2012 → nay | Giá ECN của Dukascopy; volume là tick volume |
| FRED | Lợi suất thực 10Y (DFII10), UST 10Y/2Y, breakeven 10Y, dollar index rộng, VIX, dầu WTI, Fed funds | Giá trị ngày D chỉ dùng từ 13:00 UTC ngày D+1 |
| federalreserve.gov | Ngày công bố FOMC (14:00 New York) | Lịch công bố trước nên không bị nhìn trước tương lai |
| Quy tắc BLS | Ngày NFP (8:30 New York) | Gần đúng; lệch vào dịp lễ và các đợt chính phủ đóng cửa |
| GDELT | Sắc thái tin tức (tone) và số bài về giá vàng, theo ngày, từ 2017 | Trước 2017 để trống (NaN) |

Nến được dựng theo chuẩn MT5: ngày giao dịch bắt đầu 17:00 New York, nên D1 có
5 nến một tuần và H4 mở lúc 17, 21, 1, 5, 9, 13 giờ New York.

## 2. Từ tài liệu sang feature

| Tài liệu | Ý chính | Feature (file `src/xau/features.py`) |
|---|---|---|
| Lý thuyết Dow, Cấu trúc thị trường (Ivan Kum), MST | Xu hướng = chuỗi HH/HL hoặc LH/LL; phá cấu trúc xác nhận hướng | `structure()`: swing fractal 2 nến (cấu trúc nội bộ) và 5 nến (cấu trúc swing); trạng thái xu hướng, BOS và CHoCH, số nến từ lần phá gần nhất, khoảng cách tới đỉnh/đáy swing |
| Elliott Wave | Sóng đẩy 5 nhịp, điều chỉnh 3 nhịp | Đại diện thô: số swing trong xu hướng hiện tại (`swings_in_trend`), độ dài leg tính theo ATR |
| SNR Malaysia, MSNR, MSNR Key Levels, Alchemist SnR | Mức A (kháng cự) và V (hỗ trợ) theo giá đóng cửa; mức "fresh" chưa bị râu chạm; kháng cự bị phá thành hỗ trợ | `snr_levels()`: khoảng cách tới mức gần nhất, fresh hay không, số lần chạm, số mức trong 1 ATR, mức đã đổi vai |
| ICT (Silver Bullet, Turtle Soup), Lotus MMXM, LIT | FVG, quét thanh khoản (stop hunt), premium/discount, Draw on Liquidity | `fvg()`: FVG chưa lấp, khoảng cách, giá đang trong FVG; `liquidity()`: quét đỉnh/đáy 5/20/50 nến rồi đóng lại bên trong (turtle soup), equal highs/lows; `range_pos` = premium/discount trong dealing range |
| CRT & TS Guide | Nến quét high/low của nến trước rồi đóng lại trong range | `crt_bull`, `crt_bear`, `inside_bar` |
| Wyckoff 2.0 | Tích luỹ/phân phối, spring/upthrust, effort vs result, volume profile, VWAP | `wyckoff()`: relative volume, effort/result, VWAP 20/50, POC 100 nến, độ nén range, spring/upthrust, up-volume vs down-volume |
| Quarterly Theory, Silver Bullet, Lotus (phiên NY) | Thời gian quyết định: phiên Á tích luỹ rồi London/NY mở rộng; true open | `sessions()`: giờ New York, quý của ngày, range phiên Á, giá so với range phiên Á; `period_levels()`: đỉnh/đáy/đóng cửa ngày và tuần trước, true open ngày/tuần, đã quét đỉnh/đáy hôm trước chưa |
| MSNR Key Levels (S Fx 1075), SNR Malaysia | Mức fresh/unfresh, MISS xác nhận mức, chạm bằng râu (từ chối) mới hợp lệ, SBR/RBS khi thân nến phá, QML, OCL/GAP | `_level_book()`: mỗi mức có fresh, miss, số lần râu từ chối, đổi vai khi đóng cửa xuyên qua; `ocl_levels()`: mức giữa hai nến cùng màu; `qm_levels()`: Quasimodo từ chuỗi swing H-L-HH-LL |
| CRT & TS Guide (Legacy Trading) | Nến khung lớn bị turtle soup cho biết bias; CSD = đóng cửa vượt order block cuối; PO3 (AMD) | `{d1,w1}_crt_bull_live/bear_live`: nến D1/W1 đang chạy đã quét đáy/đỉnh nến trước và quay lại trong range; `csd_bull/bear`, `ob_bull/bear_dist` |
| LIT / Power of Liquidity | Quét thanh khoản rồi CHoCH, xác nhận bằng OB, vào theo hướng đảo chiều | `lit_bull/bear`: sweep 20 nến rồi CHoCH ngược chiều trong 10 nến |
| ICT Silver Bullet | FVG hình thành trong khung 10–11 giờ New York (và 3–4, 14–15) | `kz_silver_bullet`, `kz_london`, `kz_ny` |
| Lotus MMXM | Sweep → displacement → FVG | `mmxm_bull/bear` |
| Alchemist (storyline đa khung) | Bias từ D/W/M, vào lệnh ở khung nhỏ | `attach_htf()`: gắn trạng thái cấu trúc, RSI, EMA, SNR, FVG của H4/D1/W1 (chỉ nến khung lớn đã đóng) |
| Best Loser Wins, 5P Stoploss | Quản trị rủi ro, chấp nhận thua nhỏ | Đánh giá theo R: barrier 1.5 ATR, có trừ spread |

Mọi khoảng cách được đo bằng ATR để so sánh được giữa các năm và mức giá.

### Cách đọc tài liệu
PDF có chữ được trích bằng pdftotext. PDF dạng ảnh (CRT & TS, LIT, MSNR Key Levels,
Silver Bullet, Turtle Soup...) được dựng thành ảnh trang và đọc trực tiếp.
Các file rất lớn (Flipper's Model 383 MB, Alchemist V2 136 MB, Elliott 73 MB) mới đọc
một phần; các bản trùng nhau (Secret of 411, isc.10, SNR Malaysia) chỉ đọc một bản.

## 3. Nhãn xu hướng (triple barrier)

Từ giá đóng cửa nến hiện tại, nhìn tới N nến tiếp theo:
* **+1 (tăng)**: chạm close + 1.5 ATR trước,
* **−1 (giảm)**: chạm close − 1.5 ATR trước,
* **0 (đi ngang)**: không chạm bên nào, hoặc chạm cả hai trong cùng một nến.

| Khung | N | Tương đương |
|---|---|---|
| H2 | 12 | khoảng 1 ngày |
| H4 | 12 | khoảng 2 ngày |
| D1 | 10 | khoảng 2 tuần |

## 4. Train và đánh giá

* LightGBM đa lớp, walk-forward theo năm: test năm Y, train mọi dữ liệu trước Y,
  bỏ một khoảng đệm bằng N nến để nhãn train không nhìn vào năm test.
* So với baseline: xác suất theo tỉ lệ lớp (prior), đoán lớp đông nhất, và
  "xu hướng hiện tại tiếp diễn" theo cấu trúc swing.
* Đọc kết quả theo giao dịch: long khi P(tăng) − P(giảm) > ngưỡng, short khi
  ngược lại; thắng +1R, thua −1R, hết hạn thì tính theo giá đóng; trừ spread 0.35 USD.
