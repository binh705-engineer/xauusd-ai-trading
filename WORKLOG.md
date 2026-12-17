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
