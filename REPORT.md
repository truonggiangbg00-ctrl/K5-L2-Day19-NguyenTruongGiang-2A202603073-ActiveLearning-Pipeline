# Báo cáo Day 19 · Active learning

Bản thực nghiệm có AI hỗ trợ ở các bước gán nhãn, soát nhãn gợi ý, chạy pipeline và phân tích. Các số đo trong báo cáo lấy trực tiếp từ kết quả chạy. Bộ test được commit tại `a14cbb6` trước phép đo đầu tiên.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` trên COCO. Khi đo baseline, lớp `person` được ánh xạ sang `pedestrian`. Mỗi vòng huấn luyện khởi động lại từ cùng weight này với toàn bộ nhãn đã tích lũy.
- **Bộ test** gồm 30 ảnh, chia đều cho R04, R05 và R06. Có 83 box `car`, 8 box `truck` và 14 box `pedestrian`. Bốn ảnh có 0 box theo tiêu chí của bài. Tất cả phép đo dùng cùng `labels/test.xml` đã khóa SHA-256.
- **Chọn ảnh vòng 0** bằng seed `42`. Công cụ lấy luân phiên từ bảy đoạn ghi của pool, với 3 ảnh mỗi đoạn R01–R03 và R07–R09, cùng 2 ảnh R10. Khoảng cách nhỏ nhất trong cùng đoạn là 3,25 giây. Cách chọn này giúp lô đầu có cả cảnh trong bóng râm, ngược sáng và các cảnh có xe hoặc người ở mép ảnh. Lô có 38 box `car`, 6 box `truck` và 7 box `pedestrian`.
- **Các trường hợp gán nhãn** dùng ngưỡng cao 16 px trên ảnh gốc và chỉ ôm phần nhìn thấy. Pickup thùng thấp là `car` ở `d19_037`. Thùng kéo riêng được bỏ ở `d19_220`. Hai xe buýt ở `d19_084` và người đang đạp xe ở mép phải `d19_253` nằm ngoài ba lớp mục tiêu. Các trường hợp khó phân biệt trong bóng râm được rà trên ảnh phóng to.

## 2. Kết quả từng phase

AP50 dùng ngưỡng IoU 0,50. mAP50 lấy trung bình AP50 của ba lớp. Precision, recall và F1 trong bảng dùng ngưỡng confidence 0,25.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.673 | 0.816 | 0.762 | 0.788 | 0.872 | 0.407 | 0.741 |
| round0 | 20 | 0.799 | 0.873 | 0.848 | 0.860 | 0.950 | 0.618 | 0.829 |
| round1 | 35 | 0.784 | 0.833 | 0.857 | 0.845 | 0.951 | 0.695 | 0.705 |
| round2 | 50 | 0.727 | 0.804 | 0.857 | 0.829 | 0.956 | 0.645 | 0.579 |

Ba vòng dùng 50 epoch, ảnh 640 px, `freeze=23`, batch 8, AdamW và seed 19. Thực nghiệm chạy cục bộ trên CPU bằng PyTorch 2.8.0 và Ultralytics 8.4.215. `models/final.pt` lấy từ vòng 2. Đường dẫn tuyệt đối trong metadata của checkpoint đã được đổi thành đường dẫn tương đối. Sau khi nạp lại checkpoint, toàn bộ dự đoán và các chỉ số trên bộ test khớp với lần đo ban đầu.

## 3. Từng vòng active learning

Các danh sách vòng 1 và vòng 2 do model của vòng trước tạo. Mỗi ảnh được rà trên ảnh gốc và đối chiếu với box gợi ý. Các số box lấy từ `labels/roundN.edits.json`.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và giả thuyết |
|---|---:|---|---|
| round1 | 15/15 | 62 / 5 / 1 / 7 / 9 | `d19_258`, điểm 0,9586. Pickup sáng, sedan tối và rơ-moóc chồng nhau theo góc nhìn. Model có thể khó giữ ranh giới giữa các vật khi chúng che khuất nhau. |
| round2 | 15/15 | 37 / 1 / 2 / 4 / 6 | `d19_107`, điểm 0,8329. Xe nhỏ ở xa nằm sát nhau trong ánh sáng cuối ngày, còn một xe bị cắt ở mép phải. Các chi tiết nhận dạng bị giảm khi vật nhỏ hoặc chỉ thấy một phần. |

`d19_057` được chọn vào vòng 2 với điểm mặc định 0,5000 và 0 box ở ngưỡng 0,05. Ảnh đã được rà và giữ 0 box vì các xe nhìn thấy quá xa và thấp hơn ngưỡng 16 px. Trong `d19_008`, box xe cứu thương được đổi từ `car` sang `truck` theo quy ước về xe chuyên dụng.

## 4. Phân tích

- **So với baseline COCO**, mAP50 vòng 2 tăng từ 0,673 lên 0,727. AP50 của `car` tăng từ 0,872 lên 0,956 và `truck` tăng từ 0,407 lên 0,645. `pedestrian` giảm từ 0,741 xuống 0,579. `truck` cải thiện nhiều nhất (+0,238), có thể nhờ các nhãn phân biệt van giao hàng, xe chuyên dụng và pickup thùng thấp. `pedestrian` có AP50 thấp nhất ở vòng cuối. Tập train tích lũy có 138 box `car`, 17 box `truck` và 15 box `pedestrian`. Số ví dụ người ít và các ca che khuất là hai giả thuyết cho kết quả của lớp này.
- **Diễn biến qua các vòng** đạt đỉnh ở vòng 0 với 0,799. Từ vòng 0 sang vòng 1, AP50 của `truck` tăng từ 0,618 lên 0,695, còn `pedestrian` giảm từ 0,829 xuống 0,705. Từ vòng 1 sang vòng 2, `car` tăng nhẹ lên 0,956 trong khi hai lớp còn lại giảm. Sự thay đổi có thể phụ thuộc vào thành phần ảnh được chọn và số mẫu nhỏ của từng lớp trên bộ test.
- **Bỏ sót ở `d19_266`**. Vòng 2 bỏ sót người đang cúi phía sau cốp mở tại vùng xấp xỉ `(277, 145)–(299, 190)`. Không có dự đoán `pedestrian` hợp lệ cho người này ở ngưỡng confidence 0,25 và IoU 0,50. Tư thế cúi và việc chồng với thân xe có thể làm hình dáng người khó nhận ra.
- **Nhận nhầm ở `d19_070`**. Vòng 2 dự đoán `car` với confidence 0,507 cho chiếc xe chuyên dụng bên phải trong khi nhãn là `truck`. Box dự đoán có IoU khoảng 0,903 với nhãn `truck`. Cabin giống pickup phổ thông có thể khiến model ưu tiên lớp `car`, dù xe có thùng dụng cụ chuyên dụng.
- **Ảnh chọn tự động** tập trung vào cảnh xe chồng nhau, bị cắt ở mép, vật ở xa hoặc ngược sáng. Vòng 0 rải 20 ảnh qua bảy đoạn ghi. Hai lô tự động lần lượt đến từ năm và sáu đoạn ghi. Chọn theo độ bất định giúp tìm được các trường hợp cần sửa, như xe buýt bị nhận thành `truck` ở `d19_093`. Kết quả qua ba vòng cũng cho thấy độ bất định của ảnh và độ cân bằng lớp là hai yếu tố cần theo dõi riêng.

Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. Các ví dụ trên được đối chiếu bằng `results/round2/test_predictions.csv`.

## 5. Giới hạn

- Bộ test có 30 ảnh từ ba đoạn ghi. Các ảnh cùng đoạn chia sẻ góc camera, ánh sáng và kiểu đường nên kết quả có thể phụ thuộc vào cảnh. Lớp `truck` chỉ có 8 box và `pedestrian` có 14 box, khiến một vài lỗi ảnh hưởng lớn đến điểm. Các AP này mô tả kết quả trên bộ test cố định và trên bộ nhãn có AI hỗ trợ.
- Dừng ở vòng 2 vì đã hoàn thành hai vòng active learning bắt buộc. Danh sách và pre-label vòng 3 được lưu đầu ra để có thể dùng tiếp. Nếu có thêm hai giờ, ưu tiên người đi bộ bị che khuất, van chở hàng và pickup trong các đoạn mới. Sau đó chạy thêm một nhánh chọn ngẫu nhiên cùng ngân sách gán nhãn và đánh giá trên một bộ test độc lập đã khóa trước khi đo.
