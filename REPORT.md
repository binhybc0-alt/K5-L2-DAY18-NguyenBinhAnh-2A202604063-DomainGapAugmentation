# Báo cáo Day 18

Mã số: 2A202604063
Link fork GitHub: [https://github.com/binhybc0-alt/K5-L2-DAY18-NguyenBinhAnh-2A202604063-DomainGapAugmentation](https://github.com/binhybc0-alt/K5-L2-DAY18-NguyenBinhAnh-2A202604063-DomainGapAugmentation)
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Tôi đã rà lại toàn bộ nhãn của hai tập bằng mắt, xem trực quan trên `results/test_labels.jpg` và `results/train_labels.jpg`. Với `test_real` gồm 24 ảnh (r011.jpg đến r034.jpg), kết quả là giữ nguyên 103 box (87 car và 21 person), chỉnh 5 box, thêm 0 box và xóa 35 box. Với `real_train` gồm 30 ảnh (r045.jpg đến r079.jpg), kết quả là giữ nguyên 126 box (131 car và 8 person sau khi thêm và chỉnh), chỉnh 7 box, thêm 6 box và xóa 44 box. Phần lớn box bị xóa là những hộp rất nhỏ dưới khoảng 12x12 pixel, các hộp bao quanh xe buýt lớn, và các hộp vẽ trên người đang đi xe; phần thêm là các vật thể nhỏ hoặc bị che khuất một phần mà nhãn gán sẵn bỏ sót. Lỗi gán nhãn phổ biến nhất là đường viền bao trọn một chiếc xe lớn đè lên cả người lái, khiến nhãn `person` không tách được khỏi nhãn `car`; tôi đã tách lại phần người ở những ảnh như r011.jpg và r026.jpg. Trường hợp khó quyết định là ở r015.jpg, nơi một chiếc xe cắt ngang mép phải khung hình: tôi giữ nguyên toàn bộ phần thân xe nằm trong khung và bỏ hộp của người lái chỉ vỏ mặt lộ ra ở mép trên. Sau rà nhãn, tôi đã chạy lại `labels` để ghi `datasets/` cho cả hai tập.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 55.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.6 | 67.4 | 31.7 | 88.5 |
| synth_only | 39.7 | 44.2 | 35.2 | 95.5 |

Hai baseline cho thấy khoảng cách rất lớn giữa ảnh thật và ảnh mô phỏng. Mô hình chỉ dùng ảnh thật (`real_only`) đạt AP50 49.6 trên ảnh thật nhưng đạt tới 88.5 trên ảnh mô phỏng; ngược lại mô hình chỉ dùng ảnh mô phỏng (`synth_only`) đạt 95.5 trên ảnh mô phỏng nhưng chỉ 39.7 trên ảnh thật, chênh lệch chính là 55.8 điểm AP50. Xem `results/synth_only_misses.jpg` cho thấy mô hình này có Recall rất thấp (30.6) trong khi Precision lại cao (78.6): nó chỉ dám dự đoán khi chắc chắn và bỏ sót phần lớn vật thể. Các vật thể bị bỏ sót tập trung ở những chiếc ô tô ở xa nên kích thước rất nhỏ trong khung, các xe bị che khuất một phần bởi vật cản, và người đi bộ đi giữa ánh sáng thực tế. Khác biệt nổi bật giữa ảnh thật và ảnh mô phỏng là chất lượng ánh sáng và kết cấu: ảnh mô phỏng có nền sạch, màu phẳng và độ tương phản đồng đều, còn ảnh thật như r020.jpg và r029.jpg có cả nhiễu nhiễu, bóng đổ không đều và tông màu thay đổi theo thời tiết, khiến đặc trưng màu mô phỏng không khớp với phân bố thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Lượt `thu1` giả thuyết rằng chỉ cần bổ sung ảnh mô phỏng đã đủ thu hẹp domain gap, nên tôi trộn 30 ảnh thật với 200 ảnh mô phỏng đã lọc sạch nền. Kết quả AP50 trên ảnh thật tăng từ 49.6 lên 59.3, trong đó AP50 person nhảy từ 31.7 lên 47.9 vì simulator cung cấp nhiều dáng người đi bộ đa dạng hơn bộ 30 ảnh thật. Lượt `thu2` giả thuyết tỷ lệ pha trộn tối ưu có thể nằm ở mức ít ảnh mô phỏng hơn, nên tôi giảm còn 100 ảnh mô phỏng; AP50 thật đạt 58.9, thấp hơn `thu1` 0.4 điểm, cho thấy 200 ảnh mô phỏng cho độ phủ tốt hơn. Do đó `thu3` giữ nguyên 200 ảnh mô phỏng và chỉ bật augmentation đơn giản gồm `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.3`, `scale: 0.2`. Kết quả vượt mọi dự đoán: AP50 thật nhảy vọt lên 67.1, tức +17.5 điểm so với `real_only`, với car đạt 77.9, person đạt 56.2 và Recall tăng lên 66.7. Biến đổi HSV và co giãn tỷ lệ đã thu hẹp chênh lệch về màu sắc và kích thước giữa ảnh mô phỏng và ảnh thật, nên tôi quyết định giữ hướng này làm nền. Lượt `thu4` thử augmentation nâng cao bằng pipeline offline gồm `copies: 1`, `style: fda`, `paste_car: 2`, `paste_person: 2`; AP50 thật giảm xuống 55.8, nặng nhất ở lớp person chỉ còn 41.4. Kiểm tra `results/thu4_augmented.jpg` cho thấy các vật thể được dán cắt ghép tạo viền giả rõ rệt và nhiễu phân bố màu, còn `results/thu4_batch.jpg` cho thấy box dán sai lệch so với hình dạng thật. Lượt `thu5` kết hợp augmentation đơn giản với pipeline FDA và dán vật thể, đồng thời lặp lại ảnh thật với `real: 3` và tăng lên 600 bước; AP50 thật đạt 58.3, tốt hơn `thu4` nhờ phần augmentation đơn giản và lặp ảnh thật, nhưng vẫn thua `thu3` 8.8 điểm vì nhiễu từ pipeline offline vẫn chiếm ưu thế. Cần lưu ý `results/thu4_augmented.jpg` và `results/thu5_augmented.jpg` có cùng dung lượng và sinh ra từ chung cấu hình offline với cùng seed, nên chúng là ảnh minh họa giống nhau chứ không phải bằng chứng độc lập. Kết luận của chuỗi thử nghiệm: chỉ augmentation đơn giản mới đem lại lợi ích thật, còn dán vật thể và đổi phong cách FDA có hại.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.6 | 67.4 | 31.7 | 55.6 | 75.0 | 88.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 39.7 | 44.2 | 35.2 | 30.6 | 78.6 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 59.3 | 70.7 | 47.9 | 58.3 | 75.0 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.9 | 69.6 | 48.2 | 58.3 | 77.8 | 99.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 67.1 | 77.9 | 56.2 | 66.7 | 70.6 | 99.8 |
| thu4 | 30+200+200 | 400 | 480 | 10 | 55.8 | 70.3 | 41.4 | 56.5 | 70.1 | 100.0 |
| thu5 | 90+200+200 | 600 | 480 | 10 | 58.3 | 69.3 | 47.4 | 62.0 | 69.1 | 99.8 |

Cấu hình được chọn là `thu3`: trộn 30 ảnh thật với 200 ảnh mô phỏng, bật augmentation đơn giản `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.3`, `scale: 0.2`, train 400 bước với `imgsz: 480` và `freeze: 10`. Cấu hình này đạt AP50 trên ảnh thật là 67.1, cải thiện 17.5 điểm so với `real_only` (49.6) và tốt hơn baseline `synth_only` 27.4 điểm, đồng thời nâng Recall từ 55.6 lên 66.7 và nâng AP50 person từ 31.7 lên 56.2. Tuy nhiên cần nêu rõ giới hạn của bằng chứng này: toàn bộ bảy cấu hình đều được so sánh trên cùng một tập `test_real` gồm 24 ảnh và 108 vật thể, nên việc chọn cấu hình tốt nhất qua nhiều lượt thử có thể gây quá khớp nhẹ vào chính tập so sánh (selection bias), và các chênh lệch vài điểm giữa `thu1`, `thu2`, `thu4`, `thu5` có thể chỉ là nhiễu từ ngẫu nhiên lấy mẫu và khởi tạo với cùng seed 0. Thêm vào đó, bộ 30 ảnh `real_train` vẫn còn nhỏ, nên khả năng khái quát hóa của cấu hình này cần được kiểm chứng thêm trên một tập chấm độc lập trước khi kết luận.
