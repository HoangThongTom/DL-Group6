# Báo cáo Practice 3 - Get started with Hugging Face

**Chương 4 - Fine-tune Models and Training Algorithms**

## 1. Mục tiêu
- **Exercise 1:** cài `transformers`, dùng mô hình sentiment analysis pre-train từ Hugging Face Hub, tokenize câu mẫu và phân tích cảm xúc.
- **Exercise 2:** fine-tune mô hình pre-train cho bài toán phân loại văn bản nhị phân với `transformers`, `datasets`, `evaluate` và `Trainer`.

## 2. Cách làm
- Notebook: [`practice3_huggingface.ipynb`](practice3_huggingface.ipynb) (đã chạy sẵn output).
- Thư viện: `transformers 5.27.1`, `datasets 5.2.0`, `evaluate 0.4.6`, `accelerate 1.16.0`, `torch 2.11.0 (CPU)`.
- Chạy trên CPU, dùng subset nhỏ của IMDB để thời gian fine-tune chấp nhận được (khoảng 14 phút).

## 3. Exercise 1 - Sentiment Analysis
- Mô hình: `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (DistilBERT fine-tune cho phân loại NEGATIVE/POSITIVE).
- Câu mẫu: *"This deep learning course is surprisingly clear and useful!"*
- Tokenize bằng `AutoTokenizer`: ví dụ câu trên được tách thành các token như `['[CLS]', 'this', 'deep', 'learning', 'course', 'is', 'surprisingly', 'clear', 'and', 'useful', '!', '[SEP]']`, kèm `input_ids` và `attention_mask`.
- Kết quả pipeline và kiểm tra thủ công (logits -> softmax):
  - Pipeline: `POSITIVE`, score **0,9998**.
  - Softmax từ logits cũng cho xác suất POSITIVE rất cao (≈ 0,9998), khớp với pipeline.

Kết quả trên 6 câu mẫu (`results/exercise1_sentiment_results.json`):

| Câu | Nhãn | Score |
|---|---|---:|
| This deep learning course is surprisingly clear and useful! | POSITIVE | 0,9998 |
| The lecture was boring and the exercises were too hard. | NEGATIVE | 0,9998 |
| I love the new PyTorch tutorial, it explains everything step by step. | POSITIVE | 0,9997 |
| The movie was not bad, but the ending felt rushed. | NEGATIVE | 0,9991 |
| Worst customer service I have ever experienced. | NEGATIVE | 0,9998 |
| The food was okay, nothing special. | NEGATIVE | 0,9834 |

Nhận xét: mô hình nhận diện tốt câu tích cực/tiêu cực rõ ràng. Với câu trung tính ("The food was okay, nothing special.") mô hình vẫn gán NEGATIVE với độ tự tin cao — đây là hạn chế của bài toán phân loại 2 lớp.

## 4. Exercise 2 - Finetuning DistilBERT cho phân loại nhị phân

### Dữ liệu
- Dataset: `stanfordnlp/imdb` (đánh giá phim, nhãn 0 = NEGATIVE, 1 = POSITIVE).
- Do chạy CPU, dùng 1.500 mẫu train, 500 validation, 1.000 test (shuffle seed 42).
- Tokenize bằng `distilbert-base-uncased`, `max_length=256`, truncation. Batch 16, learning rate 2e-5, 1 epoch, weight decay 0,01.

### Kết quả huấn luyện
- Thời gian fine-tune: **857,8 s** (khoảng 14 phút, CPU).
- Train loss: **0,5450** (giảm dần qua các bước, xem `results/exercise2_training_loss.png`).

| Tập | Loss | Accuracy | F1 |
|---|---:|---:|---:|
| Validation (500 mẫu) | 0,3839 | 0,860 | 0,8606 |
| Test (1.000 mẫu) | 0,3866 | **0,844** | 0,848 |

Ma trận nhầm lẫn: `results/exercise2_confusion_matrix.png`.

### Suy luận với mô hình sau fine-tune
| Câu | Nhãn | Score |
|---|---|---:|
| This movie was a masterpiece, I enjoyed every minute of it. | POSITIVE | 0,8431 |
| Terrible film, I want my two hours back. | NEGATIVE | 0,6771 |
| The plot was confusing and the acting was flat, I would not recommend it. | NEGATIVE | 0,7280 |
| A wonderful story with great acting and a beautiful soundtrack. | POSITIVE | 0,8550 |

Nhận xét: chỉ với 1.500 mẫu và 1 epoch, DistilBERT đã đạt **84,4%** accuracy trên 1.000 đánh giá phim mới. Score thấp hơn mô hình SST-2 ở Exercise 1 vì mô hình mới chỉ học 1 epoch trên subset nhỏ; tăng số mẫu/epoch sẽ cải thiện thêm.

## 5. Các file kết quả
- `results/exercise1_sentiment_results.json`: kết quả Exercise 1.
- `results/metrics.json`: cấu hình, metrics, lịch sử loss và suy luận của Exercise 2.
- `results/exercise2_training_loss.png`, `results/exercise2_confusion_matrix.png`: biểu đồ.
- `results/finetuned_distilbert_imdb/`: mô hình + tokenizer sau fine-tune (không đưa lên git vì dung lượng lớn).

## 6. Cách chạy lại
```bash
pip install transformers datasets evaluate accelerate torch
jupyter notebook practice3_huggingface.ipynb
```
Cần Internet để tải mô hình và dataset từ Hugging Face Hub. Nếu muốn nhanh hơn, giảm số mẫu trong notebook hoặc dùng GPU.
