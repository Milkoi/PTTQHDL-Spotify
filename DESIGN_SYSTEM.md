# Design System — Spotify Music Analytics

Nguồn: `ui-ux-pro-max` (`--design-system`, domain `chart`, `ux`), bản đầy đủ tại
[design-system/spotify-analytics/MASTER.md](design-system/spotify-analytics/MASTER.md).
Triển khai: [ui/theme.py](ui/theme.py) + [.streamlit/config.toml](.streamlit/config.toml).

> Dự án dùng **Streamlit** (Python), không phải React. shadcn/ui, Magic UI, Aceternity UI và Tremor
> không tương thích nên không được cài; các nguyên tắc của chúng (token, viền mảnh, bóng nhẹ, mật độ thông tin)
> được áp dụng bằng CSS tùy biến, Material Symbols (icon vector) và template Plotly.

## 1. Định hướng

Phong cách **Data-Dense Dashboard**: công cụ phân tích nội bộ, ưu tiên khả năng đọc số liệu,
bề mặt phẳng, viền 1px, bóng gần như không có, chuyển động tối thiểu (≤150 ms, tôn trọng `prefers-reduced-motion`).
Không dùng emoji làm icon, không gradient, không glassmorphism.

## 2. Màu (token)

| Token | Giá trị | Dùng cho |
|---|---|---|
| `--primary` | `#1E40AF` | Nút chính, mục đang chọn, focus ring |
| `--secondary` | `#3B82F6` | Liên kết, điểm nhấn biểu đồ |
| `--accent` | `#D97706` | Cảnh báo/nhấn rất hạn chế |
| `--bg` | `#F8FAFC` | Nền trang |
| `--surface` | `#FFFFFF` | Thẻ, bảng, ô nhập |
| `--border` | `#E2E8F0` | Viền, đường phân cách |
| `--fg` | `#0F172A` | Chữ chính (tương phản 17:1) |
| `--muted-fg` | `#475569` | Chữ phụ (tương phản 7.5:1) |
| `--destructive` | `#DC2626` | Lỗi |
| `--success` | `#15803D` | Thành công |

Bảng màu biểu đồ định danh (an toàn cho mù màu, 8 màu):
`#1E40AF #D97706 #0F766E #BE123C #0891B2 #65A30D #7C3AED #64748B`. Thang liên tục: `Blues`.
Biểu đồ phân cụm luôn dùng nhãn trực tiếp/legend + hover, không chỉ dựa vào màu.

## 3. Chữ

- UI: **Fira Sans** 400/500/600. Số liệu, KPI, bảng: **Fira Code** (`tabular-nums`).
- Thang: H1 28/34 600 · H2 20/28 600 · H3 16/24 600 · body 14/22 · caption 12/18.
- Độ rộng đoạn văn ≤ 75 ký tự; không tiêu đề quá cỡ.

## 4. Khoảng cách, bo góc, độ nổi

- Thang 4 px: 4, 8, 12, 16, 24, 32, 48. Mật độ 7/10 (dashboard).
- Bo góc: 6 px (input/nút), 8 px (thẻ, biểu đồ). Không dùng thẻ bo tròn lớn.
- Độ nổi: `0 1px 2px rgba(15,23,42,.05)`; không đổ bóng đậm.

## 5. Thành phần

| Thành phần | Quy tắc |
|---|---|
| Nút | Chính: nền primary; phụ: viền border. Hover đổi màu, không dịch chuyển layout. Disabled giảm độ tương phản. |
| Ô nhập/select | Cao 40 px, viền 1px, focus ring 2px primary, nhãn luôn hiển thị phía trên. |
| Bảng | Header nền `--bg`, chữ 12 px in hoa nhẹ, số căn phải, cuộn ngang trên mobile. |
| KPI | Viền + nền surface, nhãn nhỏ, giá trị Fira Code 24 px. |
| Điều hướng | Sidebar 264 px, nhóm "Phân tích / Mô hình / Dữ liệu", icon Material Symbols 20 px đồng nhất. |
| Trạng thái | Loading: spinner có chữ; Empty: tiêu đề + gợi ý hành động; Error: nêu nguyên nhân + cách khắc phục; Success: xác nhận ngắn. |
| Biểu đồ | Nền trong suốt, lưới `#E2E8F0`, chú giải đặt ngang bên dưới, tiêu đề 14 px. |

## 6. Responsive

Breakpoint 375 / 768 / 1024 / 1440. Lưới cột Streamlit tự xếp chồng dưới 640 px; bảng cuộn ngang;
padding trang 16 px (mobile) → 32 px (desktop); tối đa 1440 px nội dung.

## 7. Truy cập

Tương phản chữ ≥ 4.5:1, focus ring luôn hiển thị, điều hướng bằng bàn phím,
`prefers-reduced-motion` tắt chuyển động, icon trang trí đi kèm nhãn chữ.

