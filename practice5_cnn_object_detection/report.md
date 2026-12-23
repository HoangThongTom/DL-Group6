# Báo cáo Practice 5 - CNN image classification và object detection

**Chương 5 - Convolutional Neural Networks**

> Lưu ý: slide Practice 5 trong tài liệu (trang 29) chỉ có tiêu đề `Practice 5 -`, không có yêu cầu chi tiết. Vì vậy bài practice này được thiết kế theo nội dung chương: các kiến trúc CNN phổ biến, phân loại ảnh bằng CNN với PyTorch và object detection với YOLO.

## 1. Mục tiêu
- So sánh số tham số của các kiến trúc CNN phổ biến (AlexNet, VGG-16, ResNet-50, DenseNet-121, MobileNetV3, EfficientNet-B0, ConvNeXt-Tiny).
- Xây dựng và huấn luyện một CNN từ đầu trên CIFAR-10 để phân loại ảnh.
- Dùng CNN pre-train (ResNet-50 trên ImageNet) để phân loại ảnh.
- Chạy object detection với YOLO11n pre-train trên COCO, hiển thị bounding box, nhãn và độ tin cậy.

## 2. Cách làm
- Notebook: [`practice5_cnn_object_detection.ipynb`](practice5_cnn_object_detection.ipynb) (đã chạy sẵn output).
- Dữ liệu: CIFAR-10 (dùng subset 4.000 train / 1.000 validation / 2.000 test), ảnh mẫu `bus.jpg`, `zidane.jpg`.
- Chạy trên CPU.

## 3. Số tham số các kiến trúc CNN

| Kiến trúc | Số tham số (triệu) |
|---|---:|
| AlexNet | 61,1 |
| VGG-16 | 138,4 |
| ResNet-50 | 25,6 |
| DenseNet-121 | 8,0 |
| MobileNetV3-Large | 5,5 |
| EfficientNet-B0 | 5,3 |
| ConvNeXt-Tiny | 28,6 |

Biểu đồ: `results/architecture_params.png`.

Nhận xét: VGG-16 rất nặng (138,4M) do các lớp fully connected lớn; các kiến trúc hiện đại như MobileNetV3/EfficientNet-B0 chỉ khoảng 5M tham số nhờ depthwise separable convolution và compound scaling.

## 4. CNN phân loại ảnh CIFAR-10 từ đầu
Kiến trúc `SmallCNN` (357.258 tham số):
- 3 block: `Conv2d(3->32) -> BatchNorm -> ReLU -> MaxPool`, `Conv2d(32->64) -> ...`, `Conv2d(64->128) -> ...`
- Classifier: `Flatten -> Linear(128*4*4 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> 10)`.

Huấn luyện: 8 epoch, batch 64, Adam lr=1e-3, `CrossEntropyLoss`, augmentation `RandomCrop(32, padding=4)` + `RandomHorizontalFlip`.

| Chỉ số | Giá trị |
|---|---:|
| Thời gian train (CPU) | 55,6 s |
| Validation accuracy tốt nhất | 0,559 (epoch 6) |
| Test accuracy | **0,540** |
| Test loss | 1,324 |

Biểu đồ: `results/cnn_training_curves.png`, ảnh dự đoán: `results/cnn_predictions.png`.

Nhận xét: với chỉ 4.000 ảnh train và 8 epoch, CNN đạt 54% test accuracy (10 lớp, đoán ngẫu nhiên là 10%). Val accuracy tăng nhanh rồi chững lại ở epoch 6-8, cho thấy mô hình bắt đầu overfit khi dữ liệu ít. Nếu dùng toàn bộ 50.000 ảnh và train lâu hơn, độ chính xác sẽ cao hơn nhiều.

## 5. Phân loại ảnh với ResNet-50 pre-train (ImageNet)
Top-5 dự đoán của ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`) trên 2 ảnh mẫu:

| Ảnh | Top-5 dự đoán (xác suất) |
|---|---|
| `bus.jpg` | minibus (0,244), trolleybus (0,059), streetcar (0,032), police van (0,013), passenger car (0,010) |
| `zidane.jpg` | suit (0,404), Windsor tie (0,141), vestment (0,015), bulletproof vest (0,014), groom (0,013) |

Nhận xét: ResNet-50 nhận đúng loại đối tượng chính (xe buýt, bộ vest/cà vạt) dù xác suất không cao vì ảnh có nhiều đối tượng và bối cảnh phức tạp.

## 6. Object detection với YOLO11n
- Mô hình: `yolo11n.pt` (pre-train COCO, 80 lớp), `conf=0.25`, `iou=0.45`, chạy CPU.

| Ảnh | Thời gian suy luận | Đối tượng phát hiện (confidence) |
|---|---:|---|
| `bus.jpg` | 0,19 s | bus (0,940), person (0,888), person (0,878), person (0,856), person (0,622) |
| `zidane.jpg` | 0,09 s | person (0,840), person (0,779), tie (0,452) |

Ảnh có bounding box: `results/yolo_boxes_bus.png`, `results/yolo_boxes_zidane.png` (ảnh gốc có vẽ của ultralytics: `results/yolo_bus.jpg`, `results/yolo_zidane.jpg`).

Nhận xét: YOLO11n phát hiện đúng xe buýt và 4 người trong `bus.jpg`, 2 người và cà vạt trong `zidane.jpg`, thời gian suy luận dưới 0,2 s trên CPU.

## 7. Kết luận
- Đã hoàn thành: so sánh kiến trúc CNN, huấn luyện CNN phân loại ảnh từ đầu, dùng CNN pre-train để phân loại và chạy YOLO để phát hiện đối tượng.
- CNN nhỏ tự train đạt 54% trên subset CIFAR-10; transfer learning (Practice 2) hoặc dùng nhiều dữ liệu hơn cho kết quả cao hơn rõ rệt.
- YOLO11n cho kết quả object detection tốt, nhanh, dễ dùng qua thư viện `ultralytics`.

## 8. Các file kết quả
- `results/metrics.json`: toàn bộ chỉ số, lịch sử train, top-5 ImageNet, kết quả YOLO.
- `results/architecture_params.png`, `results/cifar10_samples.png`.
- `results/cnn_training_curves.png`, `results/cnn_predictions.png`.
- `results/yolo_boxes_bus.png`, `results/yolo_boxes_zidane.png`, `results/yolo_bus.jpg`, `results/yolo_zidane.jpg`.

## 9. Cách chạy lại
```bash
pip install torch torchvision ultralytics matplotlib pillow
jupyter notebook practice5_cnn_object_detection.ipynb
```
Cần dữ liệu CIFAR-10 ở `../data/cifar10/{train,test}/<class>/*.png` (chạy `python scripts/prepare_data.py` để tải) và ảnh mẫu ở `../data/sample_images/`. Lần đầu chạy, YOLO và ResNet-50 sẽ tự tải trọng số pre-train.
