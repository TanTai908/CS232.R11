# Hệ thống giấu tin đa phương tiện an toàn
**Secure Multimedia Steganography System**  
**Môn học:** CS232.R11 – Tính toán Đa phương tiện  
**Trường:** Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM
## 1. Giới thiệu

Dự án xây dựng ứng dụng giấu và trích xuất dữ liệu bí mật bên trong các phương tiện đa phương tiện. Hệ thống kết hợp:

- **LSB (Least Significant Bit):** nhúng payload vào bit ít quan trọng nhất của mẫu dữ liệu.
- **AES-GCM:** mã hóa và xác thực payload trước khi nhúng.
- **zlib:** tùy chọn nén payload để giảm dung lượng cần nhúng.
- **FastAPI:** cung cấp API cho giao diện web.
- **FFmpeg:** giải mã và mã hóa video.

Ứng dụng hỗ trợ ba nhóm phương tiện:

| Phương tiện | Định dạng/giới hạn hiện tại | Cách xử lý |
|---|---|---|
| Hình ảnh | Đầu ra PNG | Nhúng bit trên các kênh màu |
| Âm thanh | WAV PCM 16-bit | Nhúng bit trên mẫu âm thanh |
| Video | Đầu vào MP4; đầu ra MKV/FFV1 | Tách frame, nhúng trên pixel, ghép lại video |

**Lưu ý:** Audio adapter hiện hỗ trợ WAV PCM 16-bit. MP3 có thể được dùng làm tệp bí mật vì nội dung tệp được xem như byte dữ liệu; điều đó không có nghĩa adapter nhúng trực tiếp vào luồng MP3.

## 2. Tính năng

- Tính dung lượng payload tối đa của phương tiện bao phủ.
- Đóng gói tên tệp gốc cùng nội dung tệp bí mật.
- Nén payload tùy chọn bằng zlib.
- Mã hóa payload bằng AES-GCM trước khi nhúng.
- Trích xuất, giải mã, giải nén và khôi phục tên tệp.
- Giao diện web để thao tác Hide và Extract.
- Adapter riêng cho ảnh, âm thanh và video.

## 3. Kiến trúc

```text
Web UI (HTML / CSS / JavaScript)
              |
              v
        FastAPI server
              |
       +------+------+
       |             |
   Hide API      Extract API
       |             |
       v             v
  Pack filename   Read header
  Compress        Extract payload
  AES-GCM         AES-GCM decrypt
       |           Decompress
       v           Restore filename
  Media adapter       |
       |              v
       +------> Recovered file
       |
  +----+----------+
  |       |       |
Image   Audio   Video
adapter adapter adapter
                  |
                FFmpeg
```

Các adapter triển khai các thao tác chung như tính capacity, nhúng dữ liệu và trích xuất dữ liệu. Backend chịu trách nhiệm điều phối pipeline và xử lý tệp tải lên/tải xuống.

## 4. Quy trình hoạt động

### 4.1. Giấu tin

1. Người dùng chọn cover media, secret file và mật khẩu.
2. Backend đóng gói tên tệp cùng nội dung tệp bí mật.
3. Nếu được bật, payload được nén bằng zlib.
4. Payload được mã hóa và xác thực bằng AES-GCM.
5. Adapter tạo header và nhúng dữ liệu đã mã hóa vào cover media.
6. Hệ thống tạo stego media để người dùng tải xuống.

### 4.2. Trích xuất

1. Người dùng tải lên stego media và nhập mật khẩu.
2. Adapter đọc header để xác định độ dài payload.
3. Adapter trích xuất payload từ các mẫu/pixel/frame.
4. AES-GCM xác thực và giải mã payload.
5. Nếu payload đã nén, backend giải nén bằng zlib.
6. Backend khôi phục tên tệp và ghi nội dung ra tệp kết quả.

## 5. Cấu trúc thư mục

Cấu trúc dưới đây là mô tả khái quát; tên hoặc thư mục phụ có thể khác trong bản nộp cuối.

```text
multimedia_steganography/
├── adapters/
│   ├── image_adapter.py
│   ├── audio_adapter.py
│   └── video_adapter.py
├── core/
│   ├── bitstream.py
│   └── media.py
├── static/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── uploads/
├── outputs/
├── experiments/
├── server.py
└── README.md
```

Kiểm tra cài đặt:

```powershell
python --version
ffmpeg -version
ffprobe -version
```

Cài đặt bằng:

```powershell
python -m pip install -r requirements.txt
```


## 7. Khởi chạy

Mở PowerShell tại thư mục dự án, kích hoạt môi trường ảo nếu đã tạo:

```powershell
.\.venv\Scripts\Activate.ps1
```

Khởi chạy FastAPI:

```powershell
uvicorn server:app
```

Mở trình duyệt tại:

```text
http://127.0.0.1:8000
```

Trong giao diện:

- **Hide:** chọn cover media, secret file, mật khẩu; chọn nén nếu cần; nhấn Hide và tải stego media.
- **Extract:** tải stego media lên, nhập đúng mật khẩu, nhấn Extract và tải tệp được khôi phục.

## 8. Kiểm thử đã thực hiện

### Hình ảnh
- Đã kiểm thử hide/extract.
- Tệp bí mật khôi phục có SHA-256 trùng với tệp ban đầu trong phép thử được ghi nhận.

### Âm thanh
- Đã kiểm thử với cover WAV PCM 16-bit.
- Một tệp bí mật MP3 được khôi phục byte-for-byte; SHA-256 khớp.

### Video
- Đã kiểm thử trực tiếp `VideoAdapter` với MP4 mẫu và payload thử nghiệm.
- Payload trích xuất khớp với payload ban đầu; SHA-256 khớp.
- Tệp đầu ra MKV dùng video FFV1, pixel format `bgr0`; luồng âm thanh AAC được giữ lại trong phép thử.
- Thời lượng đầu ra được ghi nhận là 30.528 giây trong phép thử mẫu.

**Phạm vi kết quả:** các kết quả video trên xác nhận phép thử trực tiếp ở cấp adapter. Không nên xem đó là bằng chứng rằng mọi video hoặc toàn bộ quy trình web đều hoạt động trong mọi trường hợp. Trong quá trình tích hợp web đã gặp lỗi FastAPI không thể serialize giá trị `Infinity` của PSNR thành JSON; cần bảo đảm giá trị quality trả về là số hữu hạn hoặc `null` trước khi công bố bản cuối.

## 9. Giới hạn hiện tại

- LSB có thể bị phá hủy bởi các phép biến đổi mất dữ liệu, ví dụ tái mã hóa video bằng codec lossy.
- Video cần giải mã và mã hóa lại toàn bộ frame, do đó có thể tốn thời gian và dung lượng lưu trữ tạm.
- Audio adapter giới hạn ở WAV PCM 16-bit.
- Capacity thực tế phụ thuộc độ phân giải, số frame, số kênh và overhead của header/mã hóa.
- Tính bí mật của payload phụ thuộc vào mật khẩu và cách sinh/ dẫn xuất khóa được triển khai trong mã nguồn.
- Việc giấu tin không thay thế cho sao lưu dữ liệu hoặc một hệ thống quản lý khóa chuyên dụng.

## 10. An toàn và sử dụng

- Không dùng mật khẩu yếu hoặc tái sử dụng mật khẩu quan trọng.
- Không chia sẻ mật khẩu cùng kênh với stego media.
- Kiểm tra nguồn gốc tệp đầu vào trước khi xử lý.
- Không chỉnh sửa hoặc tái mã hóa stego media sau khi nhúng nếu muốn bảo toàn payload.
- Chỉ sử dụng hệ thống với dữ liệu và phương tiện mà bạn có quyền xử lý.

## 11. Tác giả

- **Sinh viên:** Nguyễn Tấn Tài
- **Mã môn học:** CS232.R11
- **Giảng viên:** Đỗ Văn Tiến
- **Thành viên nhóm:** Hứa Mạnh Tân

---
