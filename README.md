[README.md](https://github.com/user-attachments/files/37021136/README.md)
# Thư Phòng

Thư viện sách cá nhân chạy trên trình duyệt: đọc ePub và PDF, nghe sách, ghi chú và theo dõi thói quen đọc. Cài được lên màn hình chính điện thoại như một ứng dụng (PWA), phong cách giấy mực và thủy mặc.

## Tính năng

- **Kệ sách:** thêm sách từ máy hoặc từ liên kết, xếp theo kệ, tìm kiếm, lọc theo trạng thái đọc.
- **Đọc sách:** ePub và PDF; chỉnh giao diện Ngày / Đêm, màu giấy, phông, cỡ chữ, giãn dòng; tìm trong sách, mục lục, đánh dấu trang.
- **Tô sáng và ghi chú:** hiện chỉ dùng được với ePub.
- **Ảnh trích dẫn:** chọn mẫu, khổ ảnh và phông chữ, rồi lưu hoặc gửi cho bạn bè.
- **Nghe sách:** giọng có sẵn của máy, hoặc giọng tiếng Việt Trà Đá.
- **Giờ đọc:** mục tiêu mỗi ngày, chuỗi ngày đọc liên tiếp, ảnh thành tích tháng và năm.
- **Sao lưu và khôi phục:** xuất dữ liệu ra file để giữ hoặc chuyển máy.

## Cài đặt

App là các file tĩnh, không cần bước build. Đưa cả thư mục lên một máy chủ web có **HTTPS**.

Chạy thử trên máy tính:

```bash
python -m http.server 8000
```

Sau đó mở `http://localhost:8000`.

Trên iPhone: mở địa chỉ app bằng Safari → **Chia sẻ** → **Thêm vào MH chính**.

### Giọng đọc Trà Đá (không bắt buộc)

Mặc định app có thể tải mô hình từ Hugging Face. Muốn đặt mô hình cùng chỗ với app, chạy:

```bash
python tai-model.py
```

rồi đưa cả thư mục `trada/model` lên máy chủ. Mô hình khá nặng, nên dùng Wi-Fi.

## Dữ liệu và quyền riêng tư

Sách, tiến độ, ghi chú và giờ đọc được lưu **ngay trên thiết bị**, không có tài khoản hay đồng bộ đám mây. Xoá dữ liệu trình duyệt hoặc mất máy là mất dữ liệu, nên hãy sao lưu thường xuyên.

Một số thư viện được tải từ CDN, nên lần mở đầu cần có mạng.

## Cấu trúc thư mục

| File / thư mục | Nội dung |
|---|---|
| `index.html` | Khung trang |
| `app.js` | Logic chính: kệ sách, trình đọc, cài đặt, sao lưu |
| `time.js` | Tính giờ đọc và mục tiêu |
| `recap.js` | Ảnh thành tích tháng / năm |
| `trada-app.js`, `trada/` | Giọng đọc Trà Đá |
| `style.css`, `fonts.css` | Giao diện và phông chữ |
| `fonts/`, `art/`, `icons/` | Phông, tranh, biểu tượng |
| `sw.js` | Service worker, lưu app để dùng offline |
| `manifest.webmanifest` | Cấu hình cài lên màn hình chính |

## Khi cập nhật

Mỗi lần sửa file, tăng tên phiên bản cache trong `sw.js` (ví dụ `thuphong15-v9` → `v10`). Nếu thêm file mới, thêm nó vào danh sách `SHELL`. Trên điện thoại, đóng hẳn app rồi mở lại để nhận bản mới.

## Giấy phép

Giấy phép phông chữ nằm trong `fonts/LICENSE-*.txt`. Giấy phép phần giọng đọc Trà Đá nằm trong `trada/LICENSE` và `trada/NOTICE`.
