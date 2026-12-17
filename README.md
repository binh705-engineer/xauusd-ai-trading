# XAUUSD trend model

Model dự đoán xu hướng XAUUSD trên H2/H4/D1 từ các dấu hiệu phân tích kỹ thuật
(cấu trúc thị trường, SNR, ICT, Wyckoff, phiên giao dịch) cộng dữ liệu vĩ mô,
lịch sự kiện và sắc thái tin tức. Chi tiết ở `docs/METHODOLOGY.md`, nhật ký ở `WORKLOG.md`.

## Chạy

```bash
uv venv .venv --python 3.10 && uv pip install --python .venv -r requirements.txt
scripts/download_until_done.sh 2012-01-01          # nến M1 Dukascopy, tự thử lại khi mất mạng
PYTHONPATH=src .venv/bin/python -m xau.macro       # FRED, FOMC, GDELT
PYTHONPATH=src .venv/bin/python -m xau.dataset --rebuild-bars
PYTHONPATH=src .venv/bin/python -m xau.train --tf H2 H4 D1   # train lần lượt
```

## Worktree

Dữ liệu và kết quả nằm trong `data/` của bản checkout chính (không đưa vào git).
Mọi worktree tự dùng chung thư mục đó qua `src/xau/paths.py`, nên có thể code song
song ở nhiều worktree. Chỉ nên train một model tại một thời điểm (GPU 4 GB, RAM 7 GB).
