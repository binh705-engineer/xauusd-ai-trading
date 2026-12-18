# Kết quả huấn luyện model XAUUSD (cập nhật 18/12/2026)

Dữ liệu: nến H1 Dukascopy 2012 → 11/2026, dựng thành H2/H4/D1. Test walk-forward theo năm
2018 → 2026: mỗi năm test chỉ dùng model train trên dữ liệu trước năm đó.

## 1. Dự đoán HƯỚNG xu hướng (lên hay xuống 1.5 ATR trước): chưa có lợi thế

Đo bằng balanced accuracy theo hướng (0.5 = đoán mò, đã loại ảnh hưởng của việc vàng tăng dài hạn).

| Khung | v3 nhãn barrier | v3 nhãn xu hướng | Ghi chú |
|---|---|---|---|
| H2 | 0.506 | 0.498 | ngang đoán mò |
| H4 | 0.493 | 0.507 | ngang đoán mò |
| D1 | 0.531 | 0.519 | dao động mạnh giữa các năm (0.38 → 0.69) |

Lợi nhuận giả lập khi model "tự tin" ở D1 (+0.29R/lệnh) thấp hơn việc chỉ mua mọi nến cùng thời điểm (+0.41R),
nghĩa là phần lời đến từ xu hướng tăng của vàng, không phải từ model.

## 2. Từng setup trong tài liệu, dùng như quy tắc riêng: chưa có setup nào thắng ổn định

Xem `reports/rule_backtest.csv`. Tốt nhất trên H4: CHoCH tăng (+0.07R/lệnh, 9/14 năm dương) và
LIT sweep+CHoCH tăng (+0.06R, 8/14 năm), nhưng chưa có ý nghĩa thống kê (t ≈ 1). Các mức SNR/OCL
xuất hiện quá dày nên tự thân chúng không phân biệt được.

## 3. Dự đoán CÓ hay KHÔNG một nhịp chạy mạnh (≥ 2.5 ATR theo bất kỳ hướng nào): có tín hiệu thật

| Khung | Tầm nhìn | AUC model đầy đủ | AUC chỉ dùng biến động | Tỉ lệ có nhịp mạnh: 20% điểm cao nhất / 20% thấp nhất |
|---|---|---|---|---|
| H2 | 12 nến (~1 ngày) | **0.619** | 0.579 | 70% / 40% |
| H4 | 12 nến (~2 ngày) | **0.593** | 0.558 | 67% / 45% |
| D1 | 10 nến (~2 tuần) | **0.639** | 0.574 | 61% / 30% |

Ổn định qua các năm, và tốt hơn model chỉ dùng biến động ở phần lớn các năm. Nói cách khác, các dấu hiệu
PTKT + vĩ mô + lịch sự kiện cho biết KHI NÀO thị trường sắp chạy mạnh, nhưng chưa cho biết chạy HƯỚNG NÀO.

Khung nhỏ hơn cho tín hiệu này rõ hơn:

| Khung | AUC model đầy đủ | AUC chỉ dùng biến động | 20% cao nhất / 20% thấp nhất |
|---|---|---|---|
| H1 | **0.731** | 0.661 | 79% / 23% |
| M15 (thử trên 2017–2019) | **0.773** | 0.701 | 89% / 29% |

Hướng ở H1 là 0.510 và ở M15 là 0.507: vẫn ngang đoán mò.

## 4. Kết hợp: setup tài liệu cho hướng, model nhịp mạnh cho thời điểm

Xem `reports/combo_backtest.csv`, có trừ spread. Bộ lọc làm tăng R trung bình của phần lớn setup. Nhưng ở D1, các setup mua
sau khi lọc vẫn không hơn việc mua mọi nến "nóng" (+0.25R), tức là lời nhờ vàng tăng. Ở H4, setup bán như CSD giảm (+0.12R)
và Turtle Soup đỉnh (+0.06R) nhỉnh hơn mốc so sánh, nhưng chưa đủ ý nghĩa thống kê.

## 5. Flipper's Model

Đã thêm vùng đảo chiều −2/−2.5 và −4/−4.5 cùng Inducement. Kiểm tra riêng (`reports/flipper_backtest.csv`): chưa có setup ổn định.
Vùng lớn mua trên H4 có kết quả tốt (+0.35R, 9/10 năm dương) nhưng chỉ 22 lệnh trong 14 năm, chưa đủ để tin.

## 6. Vòng 5: thêm xác nhận khung M15, tin tức GDELT, đặc trưng Flipper (dữ liệu M1 đến 12/2026)

| Khung | Hướng (barrier / xu hướng) | AUC nhịp mạnh (đầy đủ / chỉ biến động) | Nhịp mạnh ở 20% cao / 20% thấp |
|---|---|---|---|
| M15 | 0.507 / 0.512 | **0.771** / 0.699 | 88% / 25% |
| H1 | 0.511 / 0.505 | **0.731** / 0.661 | 79% / 23% |
| H2 | 0.508 / 0.497 | **0.618** / 0.579 | 69% / 40% |
| H4 | 0.489 / 0.488 | **0.596** / 0.558 | 66% / 43% |
| D1 | 0.510 / 0.512 | **0.630** / 0.576 | 59% / 30% |

Thêm khung nhỏ và tin tức không làm dự đoán hướng tốt lên.

## 7. Dùng model nhịp mạnh để chọn thời điểm

Kiểm tra không cần hướng (`reports/timing_backtest.csv`): lúc model chấm điểm cao, giá đi xa gấp khoảng 2 lần
(H1: trung vị 3.9 ATR so với 1.8 ATR lúc thấp), nhưng cũng quét ngược mạnh hơn. Vì vậy đặt lệnh chờ hai phía vẫn chưa có lời
ổn định. Cách dùng: bạn chọn hướng theo tài liệu; model cho biết lúc nào thị trường sắp chạy (nên vào, đặt mục tiêu xa, stop đủ rộng)
và lúc nào lặng (tránh breakout).

Chạy `scripts/move_now.sh` để cập nhật dữ liệu và xem trạng thái hiện tại trong `reports/move_now.md`.

## 8. Lệnh kiểu 1:2 R:R (TP = 2 lần SL)

Đã train model dự đoán lệnh mua/bán 1:2 có chạm TP trước SL không, với SL 1 ATR và SL theo cấu trúc (sau đáy/đỉnh gần nhất),
rồi thử thêm cách "setup tài liệu cho hướng, model chọn setup nào đáng vào". Kết quả:
- Không có cách nào chọn lệnh tốt hơn đáng kể so với vào mọi nến cùng chiều và cùng độ rộng SL. Lệnh bán luôn lỗ, lệnh mua lời chủ yếu nhờ vàng tăng dài hạn.
- Điều rõ nhất: **độ rộng SL quyết định nhiều hơn điểm vào**. R trung bình mỗi lệnh 1:2 (2018–2026, đã trừ spread):

| Khung | Chiều | SL 0.5–1 ATR | SL 1–2 ATR | SL 2–3 ATR |
|---|---|---|---|---|
| M15 | mua / bán | −0.32 / −0.33 | −0.11 / −0.15 | −0.03 / −0.07 |
| H1 | mua / bán | −0.16 / −0.20 | +0.01 / −0.07 | +0.05 / −0.05 |
| H2 | mua / bán | −0.09 / −0.17 | +0.04 / −0.07 | +0.10 / −0.08 |
| H4 | mua / bán | −0.07 / −0.16 | +0.04 / −0.08 | +0.11 / −0.06 |
| D1 | mua / bán | +0.12 / −0.24 | +0.21 / −0.16 | +0.38 / −0.12 |

SL dưới 1 ATR bị nhiễu và spread "ăn" ở mọi khung. Nếu Bình hay đặt SL sát (kiểu entry LTF tinh), cần tỉ lệ thắng cao hơn 33% khá nhiều mới hoà.

## Tóm lại

- Model **dự đoán được khi nào giá sắp chạy mạnh** (ổn định, càng khung nhỏ càng rõ).
- Model **chưa dự đoán được hướng** tốt hơn ngẫu nhiên, kể cả khi chỉ xét tại các mức/setup trong tài liệu.
- Đã thử thêm xác nhận khung M15 và tin tức GDELT (vòng 5): không thay đổi kết luận.

## Model đã lưu
`data/artifacts/<khung>/<phiên bản>/model.txt` (LightGBM), kèm dự đoán out-of-sample và độ quan trọng feature.

## 9. Thử cải thiện hệ thống H4 (18/12/2026)
Chi tiết: `reports/improve_h4.csv` (`python -m xau.improve`), danh mục nhiều khung: `scripts/improve_portfolio.py`.
Chọn trên 2013–2017, kiểm tra trên 2018–2026. Hiện tại: 258 lệnh, +0.236R/lệnh, tổng 60.9R, sụt tối đa 6.4R, 8/9 năm có lời.
- **Thoát lệnh** (hoà vốn ở 0.5/1/1.5R, trailing 2–4 ATR, chốt một phần ở 1R, đóng khi xu hướng D1 đổi):
  không cách nào tốt hơn rõ. Hoà vốn ở 1.5R +0.242R (khác biệt nhỏ, không đáng kể). Trailing và chốt một phần đều kém hơn.
- **Bộ lọc vào lệnh** (chỉ khi NÓNG, phiên London/NY, độ dốc EMA50, độ biến động): bớt lệnh, tổng R thấp hơn, không ổn định hơn.
- **Ghép khung:** H4 + D1 tổng 77R nhưng D1 lỗ ở 2013–2017; thêm H2 làm sụt vốn lên 18.5R.
- **Cho phép 2–3 lệnh H4 cùng lúc (cách nhau ≥ 6 nến):** tổng 84–96R, 9/9 năm có lời, nhưng sụt tối đa 9.7–10R.
  Lời trên mỗi đơn vị sụt vốn gần như không đổi: tương đương tăng khối lượng.
- **Kết luận:** giữ nguyên hệ thống hiện tại; bot không đổi.
