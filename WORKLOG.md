# Nhật ký công việc

## 2026-12-17

- 13:58 UTC: Folder Trading trống, chưa có git. Máy: GTX 1650 4 GB, 12 nhân, RAM 7 GB, phân vùng NTFS còn ~21 GB.
- 14:05: `git init`, tạo `.venv` bằng uv, cài pandas, numpy, lightgbm 4.7, scikit-learn 1.7, pyarrow.
- 14:06: Bắt đầu tải M1 Dukascopy 2012 → 2026-12-16. Sau ~200 ngày, Dukascopy chặn tạm (timeout). Sửa downloader:
  thử lại với backoff, bỏ qua ngày lỗi để lần sau tải lại, nghỉ 0.3 s giữa các request, 2 luồng; thêm
  `scripts/download_until_done.sh` tự chờ mạng và chạy nhiều lượt tới khi đủ.
- 14:10: Đọc tài liệu PTKT (Alchemist SnR brief, Lotus MMXM, Quarterly Theory, Cấu trúc thị trường Ivan Kum,
  Wyckoff 2.0, lý thuyết Dow). Một số PDF là ảnh scan, không trích được chữ. Ánh xạ sang feature: `docs/METHODOLOGY.md`.
- 14:20: Viết `bars.py` (nến theo chuẩn MT5, ngày bắt đầu 17:00 New York), `features.py` (~130 feature),
  `labels.py` (triple barrier 1.5 ATR), `macro.py` (FRED, FOMC, NFP, GDELT), `dataset.py`, `train.py` (walk-forward).
- 14:30: Chạy thử toàn bộ pipeline trên mẫu 2012–2013: chạy được. Chưa có ý nghĩa thống kê vì dữ liệu quá ít.
- BLS chặn truy cập tự động, nên chưa có lịch CPI chính xác; NFP tính theo quy tắc của BLS.

### 15:14 UTC — dữ liệu và lượt train đầu tiên (v1)
- Dukascopy chặn tải M1 theo ngày. Chuyển sang file H1 theo tháng (180 request): 179/180 tháng có ngay, thiếu 05/2020 đang tự tải lại.
  Kiểm tra giá: D1 30/12/2024 đóng cửa 2624.26, khớp thị trường.
- FRED (8 chuỗi) và FOMC (138 cuộc họp) xong. GDELT bị giới hạn tốc độ, chuyển sang tải chậm, có cache từng đoạn.
- Dataset: H2 45.800 nến, H4 22.948, D1 3.830. Nhãn H2: 44% tăng, 44% giảm, 13% đi ngang.
- **v1 (đa lớp, mọi feature)**, test walk-forward 2018–2026:
  - H2: acc 0.442 so với đoán lớp đông nhất 0.423; logloss 0.972 so với prior 0.979. Khi tự tin (edge > 0.2) đúng hướng 54.7%, +0.05R/lệnh sau spread, khoảng 78 lệnh/năm.
  - H4: không hơn baseline (logloss 0.9687 so với 0.9684).
  - D1: kém hơn baseline "xu hướng tiếp diễn" (0.37 so với 0.48).
  - Chẩn đoán: model dựa vào feature chế độ thị trường (ATR, mức lợi suất, VIX, giờ tới NFP) để nhớ từng giai đoạn, early stopping dừng sau rất ít cây. Model nghiêng về short dù vàng tăng mạnh.

### 15:30 UTC — đọc thêm tài liệu dạng ảnh và thêm feature (v2)
- Đọc dạng ảnh: CRT & TS Guide, LIT (Power of Liquidity), MSNR Key Levels, Silver Bullet, Turtle Soup; đọc chữ SNR Malaysia (bản tiếng Việt), Alchemist Simplified.
- Feature mới và nguồn:
  - MSNR Key Levels + SNR Malaysia: mức fresh/unfresh, MISS, số lần râu từ chối, SBR/RBS khi thân nến phá → `_level_book()`.
  - MSNR Key Levels (OCL) + SNR Malaysia (GAP SNR): mức OCL giữa hai nến cùng màu → `ocl_levels()`.
  - MSNR, SNR Malaysia, Alchemist: Quasimodo QML → `qm_levels()`.
  - CRT & TS Guide: CRT của nến D1/W1 đang chạy (`*_crt_*_live`), CSD và order block (`csd_*`, `ob_*_dist`).
  - LIT: sweep rồi CHoCH (`lit_*`). Lotus MMXM: sweep, displacement, FVG (`mmxm_*`). Silver Bullet: khung giờ killzone (`kz_*`).
  - Gộp thành `setup_score` = tín hiệu tăng trừ tín hiệu giảm; thêm các cột này vào khung lớn (H4/D1/W1).
- Thay đổi cách train: bỏ feature chế độ (mức macro thô, ATR%, tháng, giờ tới sự kiện) và thay bằng cờ "trong 24h quanh FOMC/NFP"; tham số LightGBM chặt hơn; thêm chế độ nhị phân (chỉ học hướng khi giá chạm một barrier).

### 16:00 UTC — kết quả v2 và kiểm tra từng setup như một quy tắc giao dịch
- **v2** (feature mới, bỏ feature chế độ, tham số chặt):
  - Đúng hướng tổng thể vẫn thấp hơn "luôn đoán tăng" (H2 0.49 so với 0.52; D1 0.55 so với 0.59) vì vàng có xu hướng tăng dài hạn.
  - D1 nhị phân trông đẹp (70% khi tự tin, +0.36R) nhưng 95% là lệnh long trong 2024–2025; long mọi nến cùng thời điểm còn được +0.45R. Không phải kỹ năng thật.
  - H2 nhị phân: +0.24R ở ngưỡng 0.2 nhưng phần lớn lời đến từ năm 2018, không ổn định.
  - Early stopping thường dừng sau 1–3 cây, nghĩa là tập validation quá nhiễu.
  - Feature hay được dùng nhất: khoảng cách tới mức QM (D1/W1), FVG tuần, OCL tuần, LIT trên D1.
- **Kiểm tra quy tắc** (`src/xau/rules.py`, kết quả ở `data/artifacts/rule_backtest.csv`), 2013–2026, thoát ở ±1.5 ATR hoặc hết hạn, trừ spread:
  - Không setup nào có lợi thế có ý nghĩa thống kê một cách ổn định qua các năm.
  - Tốt nhất trên H4: CHoCH tăng (+0.07R/lệnh, 54% thắng, 9/14 năm dương, t = 1.2) và LIT sweep+CHoCH tăng (+0.06R, 8/14 năm).
  - Các mức SNR/OCL kích hoạt quá dày (~2000 lần/năm trên H2), nên tự thân chúng không phân biệt được.
- Hướng tiếp theo (v3): bỏ early stopping, dùng số cây cố định và trung bình 5 seed; thử thêm nhãn "xu hướng" (giá trung bình N nến tới so với giá hiện tại); đo kỹ năng bằng balanced accuracy theo hướng (0.5 = không có kỹ năng, đã loại ảnh hưởng của xu hướng tăng dài hạn).

### 16:45 UTC — v3 và model "có nhịp chạy mạnh hay không"
- v3 (5 seed, 300 cây cố định, không early stopping), nhị phân theo hướng:
  balanced accuracy H2 0.506 / 0.498, H4 0.493 / 0.507, D1 0.531 / 0.519 (nhãn barrier / nhãn xu hướng). Không có kỹ năng về hướng.
- Lọc theo khả năng có nhịp mạnh cũng không làm hướng tốt lên (H2/H4 vẫn ~0.50).
- `src/xau/train_move.py`: dự đoán có chạy ≥ 2.5 ATR trong tầm nhìn hay không. AUC H2 0.619, H4 0.593, D1 0.639,
  so với 0.58 / 0.56 / 0.57 khi chỉ dùng biến động. Đây là tín hiệu ổn định đầu tiên.
- Tổng hợp: `reports/RESULTS.md`.

### 17:30 UTC — v4: làm sạch mức MSNR/SNR, hướng tại POI khung lớn, nhãn nến kế tiếp
- Đã tải đủ 180/180 tháng (có 05/2020), dựng lại toàn bộ nến và dataset.
- Mức SNR trước đây quá dày (trung bình 27 mức trong 1 ATR trên D1). Sửa lại: chỉ lấy đỉnh/đáy rõ của đường giá đóng cửa
  (xác nhận sau 3 nến), mức hết hiệu lực sau 3 lần chạm (MSNR: "safe fresh levels used"), OCL phải gồm 2 nến thân > 0.5 ATR.
- Kết quả (balanced accuracy theo hướng, 0.5 = không có kỹ năng):
  - Nhãn barrier: D1 0.521, H4 0.497, H2 0.504.
  - Chỉ train/test tại POI khung D1/W1 (Alchemist/MSNR: chỉ giao dịch ở mức khung lớn): H4 0.489, H2 0.499.
  - Hướng nến D1 kế tiếp: 0.504. Hướng sau 5 nến D1: 0.493.
- Model nhịp mạnh vẫn ổn định: AUC D1 0.630, H4 0.595, H2 0.622.
- Kết luận đến giờ: với dữ liệu H1 trở lên, các tín hiệu PTKT trong tài liệu không dự đoán được hướng tốt hơn ngẫu nhiên khi
  kiểm tra ngoài mẫu. Thứ tiếp theo đáng thử là xác nhận ở khung nhỏ (LTF CHoCH trong POI khung lớn, đúng mô hình vào lệnh
  của tài liệu), cần dữ liệu M1/M15. Đang tải M1 rất chậm (1 request mỗi 3 giây) để không bị Dukascopy chặn; Dukascopy đang
  chặn tạm, script tự chờ.

### 18:00 UTC — thêm khung H1 và M15 (Bình yêu cầu)
- `labels.SETTINGS`: H1 tầm nhìn 12 nến, M15 tầm nhìn 16 nến (~4 giờ), barrier 1.5 ATR. Khung lớn dùng kèm: H1 → H4/D1/W1, M15 → H1/H4/D1.
- `scripts/train_tf.sh <TF>`: dựng dataset rồi train lần lượt (hướng nhãn barrier, hướng nhãn xu hướng, model nhịp mạnh).
- **H1**: hướng balanced accuracy 0.510 (barrier) / 0.505 (xu hướng); 9 năm đều trong khoảng 0.47–0.57. Lợi nhuận giả lập vẫn âm sau spread.
  Model nhịp mạnh H1 tốt nhất từ trước tới giờ: AUC 0.731 (chỉ biến động: 0.661); 20% điểm cao nhất có nhịp mạnh 79%, 20% thấp nhất 23%.
- M15 chờ dữ liệu M1 (đang tải chậm từ 2016).

### Việc làm thêm trong lúc chờ tải M1
- **Pilot M15** (`scripts/pilot_m15.sh`, dữ liệu M1 đã có: 2012–13 và 2016 → 2019, test 2017–2019):
  hướng balanced accuracy 0.507 (từng năm 0.508 / 0.495 / 0.518). Lệnh giả lập âm (−0.20R) vì spread lớn so với ATR M15.
  Model nhịp mạnh M15: AUC 0.773 (chỉ biến động 0.701); 20% điểm cao nhất có nhịp mạnh 89%, 20% thấp nhất 29%.
  File M15 tạm đã xoá; sẽ train lại khi đủ dữ liệu.
- **Setup tài liệu + bộ lọc nhịp mạnh** (`src/xau/combo.py`, `reports/combo_backtest.csv`): setup cho hướng, model nhịp mạnh cho
  thời điểm (chỉ vào khi xác suất nhịp mạnh nằm trên phân vị 70 của giai đoạn trước, tính nhân quả). Có trừ spread 0.35 USD, chia theo năm.
  - Bộ lọc nâng avg R của đa số setup, nhưng ở D1 các setup mua (vd. hỗ trợ SNR fresh +0.193R, t 2.71) vẫn thua việc mua mọi nến
    "nóng" (+0.247R): phần lời là do vàng tăng dài hạn.
  - Setup bán trong ngày nhỉnh hơn mốc "bán mọi nến nóng": H4 CSD giảm +0.122R so với −0.021R, Turtle Soup đỉnh +0.061R; t ≈ 1, chưa có ý nghĩa.
- **Flipper's Model** (đọc ảnh trang PDF, phần 1–4, 12, 28): FAM = MSNR nâng cao + ICT + Algorithmic Price Delivery + Quarterly Theory.
  Đã thêm vào `features.flipper()`:
  - Vùng đảo chiều Flipper: Fib kéo trên con sóng nhỏ cuối, −2/−2.5 là vùng đảo chiều nhỏ, −4/−4.5 là vùng lớn
    (`fam_ext_up/dn` = giá đã đi bao nhiêu lần độ dài sóng, cờ `fam_minor/major_zone_up/dn`).
  - Inducement (IDM): trong cấu trúc swing tăng, đáy internal gần nhất bị quét mà đáy swing lớn còn giữ (`idm_swept_bull/bear`, `idm_*_recent`).
  - Kiểm thử không nhìn trước vẫn đạt. Backtest quy tắc (`reports/flipper_backtest.csv`): không có setup nào ổn định.
    Tốt nhất là H4 vùng lớn mua (n=22, +0.35R, t 2.1, 9/10 năm dương) nhưng quá ít lệnh và là 1 trong 20 phép thử, nên chưa tin được.
    IDM trên H1 âm rõ (t −4 đến −5).
- Tải M1: đã xong 2016–2019; Dukascopy lại đang chặn tạm, script tự chờ rồi chạy tiếp.

### 19:45 UTC — phiên bị ngắt, chạy lại
- Các tiến trình nền dừng khi phiên trước tắt. Đã chạy lại bằng nohup: tải M1 (đang ở giữa 2021, 2016–2020 đã đủ) và vòng thử lại GDELT.
- Khi M1 xong: train M15 đầy đủ, sau đó vòng 5 cho H1/H2/H4/D1, lần lượt từng model.

### 01:35 UTC 18/12 — M15 đầy đủ xong, tạm dừng theo yêu cầu của Bình
- M1 2016 → 12/2026 và GDELT đã tải đủ. `scripts/round5.sh` (chạy lại được, đánh dấu bước xong trong `logs/round5.done`).
- **M15 (test 2018–2026)**: hướng balanced accuracy 0.507 (barrier) / 0.512 (xu hướng), vẫn ngang đoán mò.
  Model nhịp mạnh: AUC 0.771 (chỉ biến động 0.699); 20% cao nhất có nhịp mạnh 88%, 20% thấp nhất 25%. Ổn định 2018–2024 (0.76–0.82), yếu hơn 2025–26 (0.71 / 0.67).
- Đã dừng trước H1. Chạy tiếp: `nohup scripts/round5.sh > logs/round5.log 2>&1 &` (bỏ qua bước đã xong).

### 02:20 UTC 18/12 — vòng 5 xong (có xác nhận M15 + tin tức GDELT + đặc trưng Flipper)
| Khung | Hướng (barrier / xu hướng) | AUC nhịp mạnh (đầy đủ / chỉ biến động) | Nhịp mạnh ở 20% cao / 20% thấp |
|---|---|---|---|
| M15 | 0.507 / 0.512 | 0.771 / 0.699 | 88% / 25% |
| H1 | 0.511 / 0.505 | 0.731 / 0.661 | 79% / 23% |
| H2 | 0.508 / 0.497 | 0.618 / 0.579 | 69% / 40% |
| H4 | 0.489 / 0.488 | 0.596 / 0.558 | 66% / 43% |
| D1 | 0.510 / 0.512 | 0.630 / 0.576 | 59% / 30% |
- Đặc trưng M15 có trong dataset (81% số nến, vì M1 bắt đầu từ 2016) nhưng chỉ chiếm 2.7% độ quan trọng ở H1. Tin tức GDELT (`n_tone_chg`) đứng thứ 2 ở H1 nhưng không làm hướng tốt lên.
- Kết luận không đổi: dự đoán được KHI NÀO có nhịp mạnh, chưa dự đoán được HƯỚNG.

### 02:45 UTC 18/12 — dùng model nhịp mạnh để chọn thời điểm (Bình đồng ý)
- `src/xau/timing.py`, `reports/timing_backtest.csv`: kiểm tra giá trị của thời điểm mà không cần đoán hướng.
  Chiến lược thử: đặt 2 lệnh chờ ±0.5 ATR, SL 1 ATR, TP 2 ATR, có spread; chia theo xếp hạng nhân quả của xác suất nhịp mạnh.
  - Lúc "nóng" giá đi xa hơn rõ rệt: trung vị quãng thuận H1 3.9 ATR (top 10%) so với 1.8 ATR (bottom 20%); M15 4.6 so với 1.7.
  - Nhưng quét ngược cũng lớn hơn (H1 1.0 so với 0.5 ATR), nên lệnh chờ hai phía vẫn lỗ ở M15/H1/H2. H4 ngang hoà.
    D1 top 10% +0.23R (t 2.95 khi tính chồng lệnh) nhưng khi lấy lệnh không chồng nhau chỉ còn +0.14R, t 0.8: chưa chắc.
  - Kết luận: thời điểm một mình chưa đủ tạo lợi nhuận; giá trị là cho biết lúc nào nên đặt mục tiêu xa / tránh breakout,
    còn hướng phải đến từ phân tích của Bình.
- `src/xau/live.py` + `scripts/move_now.sh`: train model cuối trên toàn bộ dữ liệu (5 seed mỗi khung), cập nhật dữ liệu mới nhất
  từ Dukascopy, chấm điểm nến vừa đóng của M15/H1/H2/H4/D1 → `reports/move_now.md` (xác suất, xếp hạng, trạng thái NÓNG/lặng,
  biên độ thuận điển hình, ngưỡng 2.5 ATR bằng USD). Chỉ dùng nến đã đóng hẳn.

### 03:30 UTC 18/12 — lệnh 1:2 R:R (Bình: "lệnh tôi hay là kiểu 2R:R"; "nếu chưa tốt thì cứ tiếp tục")
- `src/xau/train_rr.py`, `scripts/rr2.sh`: mỗi nến mô phỏng lệnh mua và bán, TP = 2 × SL, có spread; nếu SL và TP cùng nến thì tính thua.
  Hai kiểu SL: 1 ATR, và theo cấu trúc (sau đáy/đỉnh internal gần nhất + 0.1 ATR, trong khoảng 0.5–3 ATR). Model: xác suất chạm TP trước SL.
  - SL 1 ATR: AUC 0.49–0.58, không phân biệt được. SL cấu trúc: AUC 0.61–0.65 nhưng chủ yếu vì học được độ rộng SL, không phải hướng;
    nhóm model tự tin có tỉ lệ thắng cao hơn (~34%) nhưng R trung bình còn tệ hơn vì SL hẹp làm spread tính theo R lớn.
  - Chỉ lệnh mua D1 có lời (vd. top 20% + nóng +0.56R, 41 lệnh không chồng nhau, t 2.4), nhưng mua mọi nến D1 cũng có lời: chủ yếu là xu hướng tăng của vàng.
  - M15 lỗ ở mọi cách (spread quá lớn so với SL).
- Thử tiếp meta-labeling (`src/xau/train_meta.py`): setup tài liệu cho hướng, model dự đoán R kỳ vọng của lệnh 1:2 để chọn setup.
  Dự đoán tỉ lệ thắng thì chọn sai (SL hẹp); dự đoán thẳng R (huber) thì H4 lệnh mua top 10% +0.128R so với mua mọi nến +0.027R. Đang chạy mọi khung.

### 04:00 UTC 18/12 — kết quả meta-labeling và độ rộng SL
- Meta-labeling (dự đoán R), SL cấu trúc, lệnh mua top 10%: H1 +0.108R, H2 +0.128R, H4 +0.128R, D1 +0.426R; lệnh không chồng nhau t 2.1–2.9.
  Lệnh bán luôn âm.
- Kiểm tra lại: model gần như chỉ chọn lệnh mua có SL rộng tối đa (trung vị 3 ATR). So với mua mọi nến có SL 2–3 ATR:
  H1 +0.096 so với +0.051, H4 +0.12 so với +0.11, D1 +0.49 so với +0.38. Phần lớn "lợi thế" là do SL rộng + xu hướng tăng của vàng, không phải do chọn setup.
- Phát hiện dùng được (`reports/rr2_by_stop_width.csv`): với lệnh 1:2, SL hẹp (< 1 ATR) lỗ ở mọi khung, cả mua lẫn bán
  (H1 −0.16R/−0.20R, M15 −0.32R); SL 2–3 ATR tốt hơn rõ. Spread + nhiễu ăn mất lệnh SL hẹp.

### 04:30 UTC 18/12 — hệ thống lệnh 1:2 theo xu hướng (Bình: "cứ làm theo cách bạn, miễn sao tốt")
- `src/xau/trend_rules.py`, `reports/trend_rules_grid.csv`: 90 biến thể mỗi khung (5 cách xác định xu hướng × 6 điểm vào × SL 1.5/2/3 ATR),
  mỗi lúc 1 lệnh, TP = 2 × SL, có spread. Chọn trên 2013–2017, kiểm tra trên 2018–2026.
  - D1/H4/H2 phần lớn biến thể dương ngoài mẫu (D1 99%, H4 92%, H2 98%) nhưng chủ yếu nhờ lệnh mua. H1 gần hoà.
  - Bộ lọc xu hướng có giá trị thật: lệnh mua có lọc +0.32R so với luôn mua +0.20R; lệnh bán có lọc +0.03R so với luôn bán −0.105R (H4).
- Hệ thống chọn (`src/xau/system_h4.py`): H4, hướng = cấu trúc D1 và EMA50 D1 đồng thuận, vào khi H4 có BOS/CHoCH internal cùng hướng,
  SL 3 ATR, TP 6 ATR, giữ tối đa 30 nến. 2018–2026: 291 lệnh (~32/năm), +0.21R/lệnh, t 3.2, tổng +62R, sụt tối đa 6.8R, 8/9 năm dương.
  Luôn mua ở cùng điểm vào: tổng +64.5R nhưng sụt tối đa 8.6R và lỗ trong 2018, 2021. Thắng chỉ ~17% vì đa số lệnh thoát theo thời gian.
  Lọc thêm "nóng": +0.24R/lệnh, 186 lệnh.
- Ảnh: `reports/charts/move_H1.png`, `move_H4.png` (dự đoán nhịp mạnh ngoài mẫu từ 1/12), `system_h4_equity.png`.

### 05:20 UTC 18/12 — độ bền, thêm khung, công cụ báo tín hiệu (Bình giao việc)
- `src/xau/robust_h4.py`, `reports/system_h4_robustness.csv` (2018–2026): mọi biến thể còn lời.
  Spread + trượt 1.5 USD: +0.17R; SL 2–4 ATR: +0.16 đến +0.23R; TP 1.5–3R: +0.19 đến +0.26R; vào trễ 1 nến: +0.21R.
  Bộ lọc nóng: bỏ lệnh khi lặng (<20%) +0.235R, sụt 6.4R (chọn dùng); chỉ khi nóng ≥70% thì quá ít lệnh, kém hơn.
- Cùng quy tắc trên khung khác (`reports/system_trend_all_tf.csv`, SL 3 ATR, bỏ khi lặng, 2018–2026):
  H1 +0.112R × ~100 lệnh/năm (sụt 24R), H2 +0.165R × ~55 lệnh/năm (sụt 22R), H4 +0.235R × ~29 (sụt 6R), D1 swing +0.317R × ~6.
  Nhưng 2013–2017 H1/H2/D1 đều âm (H1 −0.08R, H2 −0.04R, D1 −0.20R), chỉ H4 dương (+0.04R): khung nhỏ phụ thuộc vào thị trường tăng.
  Lệnh bán gần hoà ở mọi khung.
- Lấy dữ liệu trong ngày: `dukascopy.fetch_hour_m1/recent_m1` dựng nến M1 từ file tick theo giờ (file M1 theo ngày chỉ có sau khi hết ngày).
- `src/xau/signals.py` + `scripts/signal_loop.sh` (đang chạy nền, mỗi giờ phút thứ 3): cập nhật dữ liệu, ghi `reports/signals.md`
  (xu hướng, trạng thái nóng/lặng, lệnh đang mở với giá vào/SL/TP), lệnh mới thêm vào `reports/signals_log.csv` và hiện thông báo trên máy.

### 05:40 UTC 18/12 — indicator TradingView (Bình đồng ý)
- `tradingview/xau_trend_system.pine` (Pine v6) + `tradingview/HUONG_DAN.md`: cùng quy tắc với `signals.py` (cấu trúc fractal 5 + EMA50 khung D1/W1,
  BOS/CHoCH fractal 2, SL 3 ATR Wilder, TP 2R, giữ tối đa 48/36/30/20 nến, mỗi lúc 1 lệnh), vẽ vào/SL/TP, alert() có giá, bảng thống kê.
- Không có bộ lọc lặng của model. Đã thử thay bằng quy tắc đơn giản (ATR14/ATR100, giờ NY): không cải thiện, nên bỏ.
- Mô phỏng cách TradingView lấy nến D1 đã đóng (`[1]` + lookahead): H4 290 lệnh +0.209R (Python 291, +0.213R), H1 y hệt.
- Bình đã dán vào TradingView (Firefox): biên dịch không lỗi, vẽ đúng trên chart 1D OANDA:XAUUSD.
- 06:02 UTC: Telegram đã kết nối (bot của Bình), gửi thử thành công. Token và chat id chỉ nằm trong `telegram.env` (git-ignored).

### 06:30 UTC 18/12 — báo "sắp chạy mạnh" (Bình yêu cầu)
- Telegram: `signals.hot_alerts` gửi tin khi một khung chuyển sang NÓNG (chỉ lúc đổi trạng thái), kèm mốc ±2.5 ATR, tỉ lệ lịch sử, xu hướng khung lớn.
  Chọn khung trong `telegram.env` (HOT_TFS).
- TradingView: `src/xau/move_proxy.py` = logistic theo giờ NY + 4 đặc trưng biến động, chạy được trong Pine.
  AUC 2018–2026: H1 0.714 (model 0.731), H2 0.584 (0.618), H4 0.558 (0.596), D1 0.606 (0.630).
  Indicator đánh dấu ô cam (NÓNG) / xám (lặng) dưới chart, thêm dòng trạng thái trong bảng, alertcondition "Sắp chạy mạnh".
  Dùng bản gần đúng để bỏ lệnh lúc lặng làm H4 kém đi (+0.178R so với +0.213R) nên mặc định tắt; H1 gần như không đổi.

### 10:30 UTC 18/12: tự chạy sau khi bật máy
- Bình đồng ý thêm crontab `3 * * * * scripts/signal_once.sh` (flock, bỏ qua nếu ổ chưa mở). Vòng nohup cũ đã chết sau khi khởi động lại máy lúc 16:22 VN.

### 11:30 UTC 18/12: thử cải thiện hệ thống H4
- Thoát lệnh, bộ lọc, ghép khung, nhiều lệnh cùng lúc: không có bản nào tốt hơn rõ (xem RESULTS mục 9). Bot giữ nguyên.

### 12:05 UTC 21/12: tự chạy khi mở máy
- Bot lỗi mọi lượt từ 19/12 đến chiều 21/12: `.venv/bin/python` là symlink, hỏng khi ổ NTFS được mount bằng driver khác. `signal_once.sh` giờ tự chuyển sang `/usr/bin/python3.10` + thư viện trong `.venv`.
- Bình yêu cầu chạy mỗi khi mở máy: thêm crontab `@reboot` (chờ 60 giây, rồi chờ ổ đĩa tối đa ~10 phút), giữ lịch mỗi giờ phút :03.
- `recent_m1`: khi Dukascopy lỗi giữa chừng thì giữ các giờ đã tải.
- Chạy thử với môi trường giống cron: thành công sau ~17 phút (bù dữ liệu 3 ngày, mạng tới Dukascopy chập chờn). Chưa thử khởi động lại máy thật.
