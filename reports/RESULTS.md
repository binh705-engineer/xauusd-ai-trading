# Kết quả huấn luyện model XAUUSD (17/12/2026)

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

## Model đã lưu
`data/artifacts/<khung>/<phiên bản>/model.txt` (LightGBM), kèm dự đoán out-of-sample và độ quan trọng feature.
