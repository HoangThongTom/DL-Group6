# Báo cáo Practice 1 - PyTorch FashionMNIST Classification

**Chương 2 - Artificial Neural Networks**

## 1. Mục tiêu
- Làm quen với các thành phần của PyTorch: Tensor, Dataset/DataLoader, Transforms, xây dựng mô hình, Autograd, vòng lặp tối ưu hóa và lưu/đọc mô hình.
- Huấn luyện mạng neural phân loại ảnh FashionMNIST (10 lớp quần áo), đánh giá độ chính xác, thử nghiệm siêu tham số và hiển thị dự đoán.

## 2. Cách làm
- Notebook: [`practice1_fashionmnist.ipynb`](practice1_fashionmnist.ipynb) (đã chạy sẵn toàn bộ output).
- Dữ liệu: FashionMNIST (60.000 ảnh train, 10.000 ảnh test, ảnh xám 28x28).
- Transform: `ToTensor`, `Normalize(mean=0.2860, std=0.3530)`; ảnh train thêm `RandomHorizontalFlip`.
- Chia dữ liệu: 55.000 train / 5.000 validation, test giữ nguyên 10.000 ảnh.
- Mô hình MLP (Multi-Layer Perceptron): `Linear -> ReLU` lặp lại theo số lớp ẩn, có thể thêm `Dropout`, đầu ra 10 lớp.
- Hàm mất mát `CrossEntropyLoss`; vòng lặp: forward -> loss -> backward -> optimizer step.

## 3. Thử nghiệm siêu tham số
Tất cả cấu hình được huấn luyện 5 epoch trên 12.000 ảnh train và đánh giá trên 3.000 ảnh validation (CPU).

| Cấu hình | Số tham số | Thời gian (s) | Val accuracy tốt nhất | Val loss cuối |
|---|---:|---:|---:|---:|
| 1 lớp ẩn 128, Adam lr=1e-3 | 101.770 | 16,7 | **0,8547** | 0,4245 |
| 2 lớp ẩn 256-128, Adam lr=1e-3 | 235.146 | 17,7 | 0,8523 | 0,4743 |
| 2 lớp ẩn 256-128, SGD lr=1e-2, momentum 0,9 | 235.146 | 17,9 | 0,8497 | 0,4524 |
| 3 lớp ẩn 512-256-128, Adam, dropout 0,3 | 567.434 | 21,9 | 0,8487 | 0,4239 |

Biểu đồ: `results/hyperparameter_comparison.png`, `results/hyperparameter_bar.png`.

Nhận xét:
- Trên subset nhỏ và 5 epoch, mô hình nhỏ (1 lớp ẩn 128) đạt validation accuracy cao nhất và huấn luyện nhanh nhất. Các mô hình lớn hơn cần thêm dữ liệu/thời gian và có dấu hiệu overfit nhẹ (train loss giảm nhanh hơn val loss).
- Adam với lr=1e-3 hội tụ nhanh hơn SGD với lr=1e-2 trong số epoch ngắn.
- Dropout 0,3 làm giảm tốc độ học ở giai đoạn đầu nhưng cải thiện khoảng cách train/val.

## 4. Kết quả mô hình cuối
Cấu hình tốt nhất được huấn luyện lại trên toàn bộ 55.000 ảnh train, 8 epoch:

| Chỉ số | Giá trị |
|---|---:|
| Cấu hình | 1 lớp ẩn 128, Adam lr=1e-3 |
| Thời gian train (CPU) | 111,4 s |
| Validation accuracy | 0,8830 |
| Test accuracy | **0,8823** |
| Test loss | 0,3434 |
| Test accuracy sau khi load lại mô hình | 0,8823 (giống hệt) |

Biểu đồ loss: `results/final_loss_curve.png`.
Ảnh dự đoán vs thực tế: `results/predictions.png` (12 ảnh đúng + 8 ảnh sai).
Ma trận nhầm lẫn: `results/confusion_matrix.png`.

F1-score từng lớp:
- Trousers 0,979; Bag 0,974; Ankle boot 0,953; Sandal 0,949; Sneaker 0,940; Dress 0,892 (rất tốt).
- T-shirt/top 0,835; Coat 0,817; Pullover 0,799 (trung bình).
- Shirt 0,665 (thấp nhất, hay bị nhầm với T-shirt, Pullover, Coat — các lớp quần áo có hình dáng tương tự).

## 5. Lưu và đọc mô hình
- Mô hình được lưu tại `results/fashion_mnist_mlp.pt` (`state_dict` + cấu hình + accuracy).
- Sau khi load lại, accuracy trên test giống hệt (0,8823), và notebook có ví dụ dự đoán 1 ảnh mới.

## 6. Kết luận
- Đã hoàn thành đủ các bước: load dữ liệu, transform, xây dựng mạng, vòng lặp huấn luyện, đánh giá, lưu/đọc mô hình, thử nghiệm siêu tham số, vẽ loss và hiển thị dự đoán.
- MLP 1 lớp ẩn 128 đạt khoảng **88,2%** test accuracy trên FashionMNIST. Các nhóm dễ phân biệt (giày, túi, quần) có F1 > 0,94; nhóm áo (Shirt, Pullover, Coat, T-shirt) dễ nhầm lẫn nhất.
- Có thể cải thiện thêm bằng CNN, nhiều epoch hơn, learning-rate scheduler hoặc data augmentation mạnh hơn.

## 7. Cách chạy lại
```bash
pip install torch torchvision matplotlib scikit-learn
jupyter notebook practice1_fashionmnist.ipynb
```
Notebook tự tải FashionMNIST vào thư mục `../data` và ghi kết quả vào `results/`.
