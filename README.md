# Nhóm 18 — TN-STGAT demo

Dự án minh họa dự đoán đơn giá BĐS Thái Nguyên theo không gian và thời gian. Dữ liệu hiện tại được sinh giả lập, không phải 866 mẫu khảo sát hay TN-RE-ST26. Không tái lập kết quả báo cáo. Không dùng để định giá thực tế.

## Thành phần
- GATv2 trên đồ thị lân cận giả lập 27 nút; TCN đa tỷ lệ, Bi-GRU và attention, cổng hợp nhất biểu diễn thời gian.
- Huber + pinball cho ba phân vị P05/P50/P95; chia thời gian, chuẩn hóa theo train.
- Chưa có adaptive graph, đồ thị dị thể, SHAP, baseline, ablation, Web-GIS hay dữ liệu thực. Giai đoạn validation 18–21 chưa dùng để chọn mô hình. Config là tài liệu tham khảo, chưa được nạp tự động.

## Windows PowerShell (Python 3.11)
```
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/train_eval.py
```
Kết quả demo nằm trong outputs/. Cần Internet để cài thư viện. Chạy từ thư mục gốc. Chưa kiểm thử trên máy Windows.

## Thành viên
Nguyễn Trọng Minh; Nguyễn Tuấn Vũ; Nguyễn Duy Hùng; Nguyễn Văn Phong. Theo báo cáo Nhóm 18, CNTT K22L, GVHD TS. Trần Quang Quý.

## Dữ liệu
Bổ sung dữ liệu được phép công bố và ghi rõ nguồn, phân biệt tin thực và mô phỏng. Không đưa thông tin cá nhân hoặc dữ liệu chưa được phép lên GitHub. Các số liệu trong báo cáo không phải kết quả chạy của demo này.

## Demo / Web App
- **Live Web App:** [Thai Nguyen AVM](https://thainguyen-avm.ale914065.workers.dev/)

## Demo / Web App
- **Live Web App:** [Thai Nguyen AVM](https://thainguyen-avm.ale914065.workers.dev/)
