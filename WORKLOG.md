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
