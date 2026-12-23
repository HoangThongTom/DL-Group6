# DL-Group6 - Deep Learning Practice Exercises

Repo bài tập **Practice** ở cuối mỗi chương trong bộ slide môn Deep Learning (tài liệu lớp AIO).

Mỗi practice gồm:
- **Notebook Jupyter** đã chạy sẵn output (code + hình ảnh + kết quả thực tế).
- **Báo cáo ngắn** (`report.md`) tóm tắt cách làm, kết quả, nhận xét.
- **Thư mục `results/`** chứa biểu đồ, ảnh dự đoán, file JSON chỉ số.

## Danh sách bài tập

| Practice | Chương | Nội dung | Notebook | Báo cáo | Kết quả chính |
|---|---|---|---|---|---|
| Practice 1 | Chương 2 - Artificial Neural Networks | PyTorch FashionMNIST Classification: MLP, training loop, thử siêu tham số, lưu/đọc mô hình | [practice1_fashionmnist.ipynb](practice1_fashionmnist/practice1_fashionmnist.ipynb) | [report.md](practice1_fashionmnist/report.md) | Test accuracy **88,23%** |
| Practice 2 | Chương 3 - Training Deep Neural Networks | Pre-trained models (ResNet-18, VGG-11, DenseNet-121, MobileNetV2), transfer learning, fine-tuning, TensorBoard | [practice2_pretrained_models.ipynb](practice2_pretrained_models/practice2_pretrained_models.ipynb) | [report.md](practice2_pretrained_models/report.md) | Fine-tuned ResNet-18 test accuracy **82,8%** |
| Practice 3 | Chương 4 - Fine-tune Models and Training Algorithms | Hugging Face: sentiment analysis với pipeline; fine-tune DistilBERT cho phân loại IMDB | [practice3_huggingface.ipynb](practice3_huggingface/practice3_huggingface.ipynb) | [report.md](practice3_huggingface/report.md) | DistilBERT test accuracy **84,4%**, F1 0,848 |
| Practice 5 | Chương 5 - Convolutional Neural Networks | Kiến trúc CNN, CNN phân loại CIFAR-10 từ đầu, ResNet-50 ImageNet, YOLO11n object detection | [practice5_cnn_object_detection.ipynb](practice5_cnn_object_detection/practice5_cnn_object_detection.ipynb) | [report.md](practice5_cnn_object_detection/report.md) | CNN test accuracy 54,0% (subset 4k ảnh); YOLO11n phát hiện bus/person/tie |
| Practice 6 | Chương 6 - Recurrent Neural Networks | Biểu diễn chuỗi (integer/one-hot/embedding/padding/truncation), char-RNN (RNN/LSTM/GRU), word embeddings skip-gram, word LSTM | [practice6_rnn_sequence.ipynb](practice6_rnn_sequence/practice6_rnn_sequence.ipynb) | [report.md](practice6_rnn_sequence/report.md) | GRU val loss 1,98 (tốt nhất); embedding học được quan hệ ngữ pháp (`thou` -> `canst`, `dost`, `shalt`) |

Ghi chú:
- **Chương 1** không có slide Practice (chỉ có trang "Where to Find Deep Learning Exercises" và "Dataset"), nên không có bài làm riêng cho chương 1.
- **Practice 5**: slide trong tài liệu chỉ có tiêu đề `Practice 5 -`, nên bài được thiết kế theo nội dung chương (CNN image classification + object detection YOLO). Chi tiết ghi trong báo cáo.
- Các practice khác đã bám sát yêu cầu trên slide (Practice 1, Practice 2, Practice 3, Practice chương 6).

## Cấu trúc repo

```
.
├── README.md
├── requirements.txt
├── scripts/
│   └── prepare_data.py          # tải CIFAR-10, FashionMNIST, Tiny Shakespeare, ảnh mẫu
├── practice1_fashionmnist/
│   ├── practice1_fashionmnist.ipynb
│   ├── report.md
│   └── results/                 # biểu đồ, ảnh dự đoán, metrics.json, model .pt (local)
├── practice2_pretrained_models/
│   ├── practice2_pretrained_models.ipynb
│   ├── report.md
│   └── results/                 # biểu đồ, metrics.json, log TensorBoard
├── practice3_huggingface/
│   ├── practice3_huggingface.ipynb
│   ├── report.md
│   └── results/                 # biểu đồ, metrics.json, exercise1_sentiment_results.json
├── practice5_cnn_object_detection/
│   ├── practice5_cnn_object_detection.ipynb
│   ├── report.md
│   └── results/                 # biểu đồ, ảnh YOLO, metrics.json
└── practice6_rnn_sequence/
    ├── practice6_rnn_sequence.ipynb
    ├── report.md
    └── results/                 # biểu đồ loss, văn bản sinh ra, từ gần nhất, metrics.json
```

Không đưa lên git: tài liệu PDF gốc, dữ liệu (`data/`), mô hình lớn và checkpoint (`finetuned_distilbert_imdb/`, `checkpoints/`, `*.pt`).

## Cài đặt và chạy lại

Yêu cầu: Python 3.10+ (đã kiểm tra với Python 3.14, PyTorch 2.11 CPU).

```bash
# 1. Cài thư viện
pip install -r requirements.txt

# 2. Tải dữ liệu vào ./data (FashionMNIST, CIFAR-10, Tiny Shakespeare, ảnh mẫu)
python scripts/prepare_data.py

# 3. Mở notebook (chạy lần lượt từ trên xuống dưới)
jupyter notebook
```

Nếu dùng Google Colab: upload notebook và chạy `pip install` theo `requirements.txt`; các đường dẫn dữ liệu đang tương đối theo thư mục notebook (`../data`) nên cần đặt notebook trong đúng thư mục practice như trong repo.

Lưu ý: các notebook được chạy trên **CPU** với subset nhỏ để hoàn thành trong thời gian ngắn; kết quả trong báo cáo là kết quả thực tế của lần chạy này. Trên GPU hoặc với toàn bộ dữ liệu, độ chính xác sẽ cao hơn.
