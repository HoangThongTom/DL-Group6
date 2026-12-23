# Báo cáo Practice 2 - Pre-trained neural network architectures

**Chương 3 - Training Deep Neural Networks**

## 1. Mục tiêu
- Tải và sử dụng các mô hình đã pre-train trong `torchvision.models` (ResNet, VGG, DenseNet, MobileNet).
- Thay lớp phân loại cuối, đóng băng các lớp trước (transfer learning) hoặc mở băng các lớp cuối (fine-tuning).
- Thử nghiệm siêu tham số và theo dõi quá trình train bằng TensorBoard.
- Chuẩn bị dữ liệu bằng `torchvision.transforms` + `DataLoader`, train và đánh giá trên tập test.

## 2. Cách làm
- Notebook: [`practice2_pretrained_models.ipynb`](practice2_pretrained_models.ipynb) (đã chạy sẵn output).
- Dữ liệu: CIFAR-10 (10 lớp ảnh màu 32x32), dùng subset 2.500 ảnh train / 500 validation / 1.000 test. Ảnh được resize lên 128x128 và normalize theo thống kê ImageNet (0.485/0.456/0.406, std 0.229/0.224/0.225). Ảnh train có thêm `RandomHorizontalFlip`.
- Batch size 32, chạy trên CPU.
- Các mô hình: `resnet18`, `vgg11`, `densenet121`, `mobilenet_v2` với `weights="DEFAULT"` (pre-train trên ImageNet).

## 3. Thử nghiệm các mô hình pre-train (feature extraction)
Mỗi backbone được đóng băng hoàn toàn, thay classifier bằng `Identity` để lấy vector đặc trưng. Một lớp `Linear(feature_dim -> 10)` mới được train 10 epoch trên đặc trưng đã trích xuất, Adam lr=1e-3.

| Mô hình | Tham số backbone | Số chiều đặc trưng | Thời gian trích xuất (3.500 ảnh, CPU) | Test accuracy |
|---|---:|---:|---:|---:|
| resnet18 | 11.176.512 | 512 | 30,9 s | 0,596 |
| vgg11 | 9.220.480 | 512 | 60,6 s | 0,447 |
| densenet121 | 6.953.856 | 1.024 | 71,7 s | 0,643 |
| mobilenet_v2 | 2.223.872 | 1.280 | 24,2 s | **0,734** |

Biểu đồ: `results/pretrained_comparison.png`.

Nhận xét:
- MobileNetV2 vừa nhanh nhất vừa cho accuracy cao nhất khi chỉ train linear head (73,4%), vì đặc trưng của nó phù hợp và số chiều lớn (1.280).
- VGG11 cho kết quả thấp nhất (44,7%) dù nặng; với chỉ 2.500 ảnh và linear head đơn giản, mô hình chưa tận dụng tốt.
- ResNet18 và DenseNet121 ở mức trung bình; đặc trưng ImageNet không tối ưu cho ảnh CIFAR-10 kích thước nhỏ nếu không fine-tune.

## 4. Thay đổi siêu tham số (learning rate)
Train lại linear head trên đặc trưng ResNet-18 đã trích xuất, 10 epoch, full-batch, Adam:

| Learning rate | Test accuracy | Loss cuối |
|---:|---:|---:|
| 1e-4 | 0,121 | 2,4863 |
| 1e-3 | 0,480 | 1,5883 |
| 1e-2 | 0,603 | 1,0080 |

Biểu đồ: `results/learning_rate_comparison.png`.

Nhận xét: trong 10 bước cập nhật, lr quá nhỏ (1e-4) hội tụ rất chậm; lr=1e-2 học nhanh nhất. (Kết quả ở mục này lệch nhẹ so với bảng mục 3 do trọng số khởi tạo của head khác nhau giữa hai lần chạy.)

## 5. Transfer learning và fine-tuning ResNet-18
Quy trình 2 giai đoạn:
- **Giai đoạn 1 (transfer learning):** đóng băng toàn bộ backbone, thay `fc = Linear(512, 10)`, chỉ train `fc` với Adam lr=1e-3, 3 epoch.
- **Giai đoạn 2 (fine-tuning):** mở băng block cuối `layer4` cùng `fc`, train với Adam lr=1e-4, 2 epoch, gradient clipping 1.0.
- Sau khi mở băng: 8.398.858 / 11.181.642 tham số được train.

Lịch sử huấn luyện:

| Epoch | Giai đoạn | Train loss | Train acc | Val loss | Val acc |
|---:|---|---:|---:|---:|---:|
| 1 | frozen backbone | 1,5964 | 0,4632 | 1,0655 | 0,680 |
| 2 | frozen backbone | 0,9613 | 0,7008 | 0,8363 | 0,726 |
| 3 | frozen backbone | 0,8024 | 0,7440 | 0,7729 | 0,734 |
| 4 | fine-tune layer4 | 0,6000 | 0,7892 | 0,5143 | 0,826 |
| 5 | fine-tune layer4 | 0,2563 | 0,9140 | 0,4545 | 0,838 |

Kết quả test: **accuracy 0,828**, loss 0,510.

Biểu đồ: `results/finetune_curves.png`, dự đoán: `results/predictions.png`.

Nhận xét: chỉ cần mở băng block cuối `layer4` với learning rate nhỏ, val accuracy tăng từ 73,4% lên 83,8% và test đạt 82,8%. Fine-tuning cải thiện rõ rệt so với chỉ dùng đặc trưng đóng băng (59,6% -> 82,8%). Các lớp dễ nhầm là cat (F1 0,72), dog (0,76) do ảnh nhỏ và subset ít.

## 6. TensorBoard
- Log được ghi vào `results/tensorboard` bằng `SummaryWriter`: ảnh mẫu (`data/sample_batch`), loss/accuracy khi so sánh các mô hình (`compare/<model>/*`), loss/accuracy và learning rate khi fine-tune (`finetune/*`), siêu tham số cuối (`finetune/test_acc`).
- Cách xem:
```bash
tensorboard --logdir results/tensorboard
```

## 7. Kết luận
- Đã thực hiện đủ các bước: load mô hình pre-train, xem kiến trúc và số tham số, thay lớp cuối, đóng băng/mở băng, chuẩn bị dữ liệu, train, đánh giá, TensorBoard và so sánh siêu tham số.
- Transfer learning + fine-tuning ResNet-18 đạt **82,8%** test accuracy trên 1.000 ảnh CIFAR-10, cao hơn hẳn chỉ train linear head (59,6%).
- MobileNetV2 là lựa chọn tốt nhất khi chỉ trích xuất đặc trưng (nhanh, nhẹ, 73,4%).

## 8. Cách chạy lại
```bash
pip install torch torchvision tensorboard scikit-learn matplotlib
jupyter notebook practice2_pretrained_models.ipynb
```
Cần dữ liệu CIFAR-10 trong `../data/cifar10/{train,test}/<class>/*.png` (cấu trúc `ImageFolder`).
