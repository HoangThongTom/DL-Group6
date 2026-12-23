# Báo cáo Practice 6 - Sequence representation, char-RNN và word embeddings

**Chương 6 - Recurrent Neural Networks**

## 1. Mục tiêu
- Trình bày cách biểu diễn chuỗi cho RNN: integer encoding, one-hot encoding, embeddings, padding và truncation.
- Cài đặt và huấn luyện character-level RNN (tham khảo `karpathy/char-rnn`) để sinh văn bản giống Shakespeare.
- Huấn luyện word embeddings bằng skip-gram + negative sampling (ý tưởng từ `deependujha/Word-Embedding-PyTorch`) và xem các từ gần nhau trong không gian vector.

## 2. Cách làm
- Notebook: [`practice6_rnn_sequence.ipynb`](practice6_rnn_sequence.ipynb) (đã chạy sẵn output).
- Dữ liệu: Tiny Shakespeare (~1,11 MB, tải từ repo `karpathy/char-rnn`), lưu ở `../data/tinyshakespeare.txt`.
- Chạy trên CPU, dùng 200.000 ký tự đầu cho char-RNN để thời gian huấn luyện ngắn.

## 3. Biểu diễn chuỗi
Câu mẫu: *"the king loves the queen"*.

- **Integer encoding:** từ điển vocabulary được xây từ câu, mỗi từ nhận một số nguyên (ví dụ `the -> 3`, `king -> 0`, ...).
- **One-hot encoding:** mỗi từ là vector nhị phân dài bằng kích thước vocabulary, chỉ có 1 vị trí bằng 1.
- **Embedding:** `nn.Embedding(vocab_size, 4)` trả về ma trận `(5, 4)` — vector dày, có thể học được, thay cho one-hot.
- **Padding / truncation:** chuỗi ngắn được thêm `<pad>` (id 0) cho đủ `max_len`, chuỗi dài bị cắt còn `max_len` ký tự, kèm `mask` (1 = token thật, 0 = padding).

  Ví dụ với `max_len = 5`:
  - "the king loves the queen" -> `[2, 3, 4, 2, 5]`, mask `[1, 1, 1, 1, 1]`
  - "romeo loves juliet very much" -> `[6, 4, 7, 1, 1]`, mask `[1, 1, 1, 1, 1]` (từ lạ -> `<unk>` = 1)
  - "to be or not to be, that is the question" -> `[1, 1, 1, 1, 1]`, mask `[1, 1, 1, 1, 1]` (bị cắt còn 5 token)

## 4. Char-RNN: so sánh RNN, LSTM, GRU
Cấu hình chung: vocabulary 65 ký tự, `emb_dim=32`, `hidden_dim=128`, sequence length 64, batch 64, 5 epoch, Adam lr=3e-3, gradient clipping 1.0. Huấn luyện trên 180.000 ký tự, validation trên 20.000 ký tự.

| Mô hình | Số tham số | Train loss cuối | Val loss cuối | Thời gian train (5 epoch) |
|---|---:|---:|---:|---:|
| RNN | 30.718 | 1,9170 | 2,0548 | 5,5 s |
| LSTM | 92.926 | 1,9741 | 2,0893 | 6,5 s |
| GRU | 72.190 | 1,8462 | **1,9822** | 12,9 s |

Biểu đồ loss: `results/char_rnn_loss_curves.png`.

Nhận xét:
- Sau 5 epoch, cả 3 mô hình đều học được cấu trúc của kịch bản (tên nhân vật, xuống dòng, chữ in hoa) nhưng văn bản sinh ra còn nhiều từ vô nghĩa do thời gian train ngắn và dữ liệu ít.
- GRU có val loss tốt nhất (1,98), tiếp theo là RNN (2,05) và LSTM (2,09). Với huấn luyện lâu hơn, LSTM/GRU thường vượt RNN vì giữ được thông tin dài hạn.

Ví dụ văn bản sinh ra (temperature 0,8, prompt `"ROMEO: "`, 300 ký tự, đầy đủ trong `results/char_rnn_samples.txt`):
- GRU: `ROMEO: I smomeblell as ward the were mome of the mavely so shall fullore be the weep; and son yill fair the nack...`
- LSTM: `ROMEO: heat of th mands ald. / MENENIUS: / Ore wors...`
- RNN: `ROMEO: you preares / To not upseen, rain, fir not eaf all keat...`

Ảnh hưởng của temperature (dùng mô hình tốt nhất - GRU):

| Temperature | Đặc điểm văn bản |
|---:|---|
| 0,5 | Bảo thủ, lặp lại nhiều cụm từ an toàn |
| 0,8 | Cân bằng giữa mạch lạc và đa dạng (mặc định) |
| 1,0 | Đa dạng hơn, xuất hiện nhiều từ lạ |
| 1,2 | Ngẫu nhiên nhất, nhiều từ không có nghĩa |

Văn bản đầy đủ ở 4 mức temperature nằm trong `results/char_rnn_samples.txt`.

## 5. Word embeddings: Skip-gram + Negative Sampling
- Corpus: 400.000 ký tự đầu của Tiny Shakespeare, tokenize thành từ (lowercase).
- Vocabulary: 2.000 từ phổ biến nhất + `<unk>` (2.001 token).
- Cấu hình: embedding dimension 64, window 2, 5 negative samples, 3 epoch, Adam lr=2e-3, batch 1024.
- Loss qua các epoch: 6,244 -> 5,770 -> 5,622 -> 5,448 (biểu đồ `results/word2vec_loss.png`).

Từ gần nhất theo cosine similarity (`results/word_embeddings_neighbors.json`):
- `queen` -> margaret, elizabeth, anne, cousins: là các tên nữ hoàng/nhân vật nữ trong kịch — hợp lý.
- `thou` -> canst, pale, he, thyself, dost, shalt: các đại từ/động từ cổ đi cùng ngôi với "thou" — hợp lý về ngữ pháp.
- `eyes` -> body, hands, eye, ears: nhóm từ chỉ bộ phận cơ thể — hợp lý.
- `heart` -> head, fortune, name, cheeks, tongue, soul: một phần liên quan đến cơ thể/cảm xúc.
- `king` -> ii, richard, iii, iv, norfolk: chủ yếu là tên vua/nhân vật lịch sử trong kịch.
- `love`, `sword`, `night` chưa cho kết quả tốt: các từ gần nhất có cosine rất cao (~0,98-0,99) nhưng nghĩa không liên quan.

Biểu đồ PCA: `results/embedding_pca.png`.

Nhận xét: skip-gram học được một số quan hệ ngữ nghĩa/ngữ pháp đơn giản dù chỉ train vài epoch. Với corpus nhỏ, ít epoch và negative sampling đơn giản, embedding dễ bị "co cụm" (cosine similarity gần 1 cho nhiều từ). Cần corpus lớn hơn, nhiều epoch hơn, subsampling từ phổ biến và negative sampling nhiều hơn để cải thiện.

## 6. Bonus: word-level LSTM với `nn.Embedding`
Kết hợp embedding với LSTM để dự đoán từ tiếp theo trên 80.000 token đầu tiên:
- Vocabulary 2.001, `emb_dim=64`, `hidden_dim=128`, sequence length 16, batch 128, 4 epoch, Adam lr=3e-3.
- Loss: 6,244 -> 5,770 -> 5,622 -> 5,448.

Văn bản sinh ra (temperature 0,8, đầy đủ trong `results/word_lstm_samples.txt`):
- `romeo and <unk> the noble him to give <unk> to thee and in <unk> sicinius i come my lord...`
- `the king york and will would <unk> the city and <unk> and many it is <unk> king how flatter...`
- `i love your head of this <unk> to the <unk> <unk> and <unk> upon this good <unk>...`

Nhận xét: mô hình học được cấu trúc cụm từ và tên riêng, nhưng còn nhiều `<unk>` do vocabulary giới hạn 2.000 từ. Tăng vocabulary và thời gian train sẽ cho câu mạch lạc hơn.

## 7. Các file kết quả
- `results/metrics.json`: toàn bộ chỉ số, lịch sử loss, văn bản sinh ra và từ gần nhất.
- `results/char_rnn_loss_curves.png`, `results/char_rnn_samples.txt`.
- `results/word2vec_loss.png`, `results/word_embeddings_neighbors.json`, `results/embedding_pca.png`.
- `results/word_lstm_samples.txt`.

## 8. Cách chạy lại
```bash
pip install torch numpy matplotlib
jupyter notebook practice6_rnn_sequence.ipynb
```
Notebook tự tải Tiny Shakespeare vào `../data/tinyshakespeare.txt` nếu chưa có.
