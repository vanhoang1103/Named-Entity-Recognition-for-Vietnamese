# Vietnamese NER on WikiANN

So sánh CRF và XLM-RoBERTa cho nhận diện thực thể tiếng Việt trên cấu hình `vi` của WikiANN. Các nhãn gồm người (PER), tổ chức (ORG), địa điểm (LOC) và nhãn ngoài thực thể (O).

> WikiANN được xây dựng từ Wikipedia và có thể chứa nhãn tự động chưa chính xác. Kết quả của dự án chỉ mô tả hiệu năng trên cấu hình WikiANN tiếng Việt, không đại diện mặc định cho tin tức hay mọi văn bản tiếng Việt.

## 1. Yêu cầu

- Python 3.10 hoặc 3.11
- RAM tối thiểu 8 GB; GPU NVIDIA được khuyến nghị để fine-tune XLM-R. Có thể chạy CPU nhưng sẽ chậm.
- Kết nối Internet lần đầu để tải dataset và model.

### Dùng GPU NVIDIA

Script mặc định (`--device auto`) ưu tiên CUDA, và chỉ dùng CPU khi PyTorch không nhận diện được CUDA. Sau khi cài `requirements.txt`, mở [PyTorch Get Started](https://pytorch.org/get-started/locally/), chọn Windows / Pip / Python và phiên bản CUDA được trang đề xuất, rồi chạy nguyên lệnh cài đặt mà trang tạo ra trong terminal đang dùng cho project. Việc này thay bản PyTorch CPU bằng bản có CUDA. Huấn luyện dùng LoRA, gradient checkpointing và mixed precision trên CUDA để giảm nhu cầu VRAM.

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

Chỉ chạy huấn luyện khi lệnh kiểm tra in `True` và tên GPU. Có thể yêu cầu CUDA rõ ràng để tránh vô tình chạy CPU:

```powershell
python -m src.train_transformer --device cuda --batch-size 1 --max-length 96
```

Nếu muốn CPU fallback tự động khi CUDA không khả dụng, bỏ `--device cuda` hoặc dùng `--device auto`. GPU có VRAM thấp có thể cần `--batch-size 1` hoặc `2`.
Để giữ effective batch size lớn hơn mà vẫn giảm bộ nhớ đỉnh, có thể dùng
`--gradient-accumulation-steps`; ví dụ batch vật lý 1 và tích lũy 8 bước cho
effective batch size 8.

## 2. Cài đặt (Windows PowerShell)

```powershell
cd vietnamese-ner-wikiann
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu lệnh `py -3.11` không có trên máy, cài Python 3.10/3.11 hoặc thay bằng `python -m venv .venv`.

## 3. Dữ liệu

Dữ liệu tải trực tiếp từ Hugging Face bằng `datasets`, không cần link do giảng viên cung cấp:

- Dataset: [unimelb-nlp/wikiann](https://huggingface.co/datasets/unimelb-nlp/wikiann)
- Cấu hình: `vi`
- Các split được dùng nguyên trạng: `train`, `validation`, `test`
- Trường đầu vào: `tokens`; nhãn: `ner_tags`

Không commit bản sao dataset hoặc model vào GitHub. Lần đầu chạy cần Internet; thư viện Hugging Face sẽ cache dữ liệu cục bộ. Hãy xem dataset card và giấy phép/điều khoản hiện hành trước khi phân phối dữ liệu hoặc kết quả.

### Bổ sung PhoNER_COVID19 vào tập train

Tùy chọn `--include-phoner-covid` tải tập **train** syllable-level từ [VinAIResearch/PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19) ở một commit cố định, lưu local dưới `data/phoner_covid19/` rồi nối vào WikiANN train. Các split validation/test vẫn chỉ là WikiANN và không bị trộn dữ liệu huấn luyện vào. Ánh xạ nhãn:

| PhoNER_COVID19 | WikiANN |
|---|---|
| `NAME` | `PER` |
| `ORGANIZATION` | `ORG` |
| `LOCATION` | `LOC` |
| Các loại khác (`DATE`, `AGE`, bệnh, mã bệnh nhân, v.v.) | `O` |

PhoNER_COVID19 thuộc miền tin tức COVID-19; thêm dữ liệu có thể giúp ở miền này nhưng **không đảm bảo** cải thiện kết quả trên mọi văn bản. Nhãn `LOCATION`/`ORGANIZATION` và quy tắc gán nhãn của hai nguồn cũng có thể khác nhau. Luôn so sánh validation F1 trước khi kết luận.

README của PhoNER_COVID19 giới hạn sử dụng cho nghiên cứu/giáo dục, yêu cầu trích dẫn bài NAACL 2021 và cấm phân phối bộ dữ liệu hoặc bản đã chỉnh sửa. Dữ liệu tải về được `.gitignore` loại khỏi repository; không đưa thư mục `data/phoner_covid19/` vào ZIP nộp bài. Hãy xác nhận điều khoản với giảng viên nếu cần chia sẻ artifact.

Kiểm tra tổng train sau khi tải/gộp:

```powershell
python -m src.check_data --include-phoner-covid
```

Kiểm tra dataset và ánh xạ nhãn:

```powershell
python -m src.check_data
```

### Sửa nhãn đã xác minh trong WikiANN train

Đã duyệt thủ công 76 ORG chỉ gồm chữ số trong Train: 73 trường hợp là năm/bản ghi kết quả thi đấu hoặc tên album số `1989`, không thuộc PER/ORG/LOC; 3 mảnh số/quote còn mơ hồ được giữ nguyên. Danh sách 73 span đã xác minh nằm trong `data/verified_wikiann_train_corrections.json`. Loader kiểm tra chính xác token và nhãn gốc trước khi thay đổi; manifest mới có thể chỉ rõ nhãn gốc và nhãn đích cho từng token để giữ BIO hợp lệ khi chuyển loại thực thể. Nếu dữ liệu upstream khác, quá trình dừng với lỗi thay vì sửa nhầm. File dữ liệu gốc không bị chỉnh sửa.

Validation và Test không nhận các sửa đổi này. Mặc định huấn luyện cũng không bật corrections để giữ baseline có thể tái lập; bật rõ ràng khi kiểm toán hoặc train cấu hình đã sửa:

```powershell
python -m src.audit_dataset --apply-verified-corrections --output results/data_quality_audit_corrected.json
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --lora-rank 16 --lora-alpha 32 --apply-verified-corrections --resume none
python -m src.train_crf --apply-verified-corrections --model-path models/crf_verified_corrections.joblib --output results/crf_validation_verified_corrections.json
```

Train có corrections là một thí nghiệm mới; không resume checkpoint của baseline chưa sửa. Thêm `--no-promote` để lưu run và metric validation mà không thay adapter đang được chọn ở `models/xlmr_lora/`. Dùng cờ này cho mọi ablation khi cần giữ nguyên baseline E5. Lệnh CRF ở trên lưu model và báo cáo riêng, không ghi đè baseline. So sánh baseline/corrected trên cùng Validation và giữ F1 từng loại, đặc biệt ORG, trước khi chọn mô hình.

## 4. Huấn luyện và đánh giá

### CRF baseline

`train_crf` chỉ dùng train và validation để chọn mô hình; test được giữ riêng:

```powershell
python -m src.train_crf --include-phoner-covid
```

Mô hình lưu ở `models/crf.joblib`, metric validation ở `results/crf_validation.json`. Dùng cùng cờ dữ liệu cho CRF và XLM-R để so sánh công bằng.

### XLM-RoBERTa

```powershell
python -m src.train_transformer
```

Mặc định dùng `xlm-roberta-base` với LoRA (rank 8, alpha 16), chỉ cập nhật adapter và đầu phân loại NER; đồng thời bật gradient checkpointing và mixed precision khi chạy CUDA. Với GPU 4 GB, bắt đầu bằng batch 1 và độ dài tối đa 96:

```powershell
python -m src.train_transformer --device cuda --epochs 3 --batch-size 1 --max-length 96 --learning-rate 2e-5 --include-phoner-covid --resume none
```

`--resume none` bắt đầu lượt LoRA mới với dữ liệu bổ sung; checkpoint cũ được tạo không có PhoNER không được dùng. Nếu muốn tiếp tục lượt đã có, giữ nguyên các tham số và cờ dataset của lần chạy đó, bỏ `--resume none`.

Terminal hiển thị thiết bị được dùng, tiến độ batch, phần trăm toàn lượt huấn luyện, thời gian đã chạy, ETA, loss hiện tại và batch/giây. Sau mỗi epoch, script in Validation F1 cho argmax thường và BIO-constrained. Các thí nghiệm được lưu riêng theo cấu hình trong `models/xlmr_lora_runs/` và `results/xlmr_validation_<config>.json`; mô hình có Validation F1 cao nhất được đặt làm adapter hiện hành ở `models/xlmr_lora/`. Checkpoint resumable được lưu sau mỗi 500 batch trong `models/xlmr_checkpoints/`. Khi chạy lại cùng lệnh và cùng tham số, checkpoint tương thích mới nhất được tự động khôi phục. Nếu nhấn `Ctrl+C`, script cũng cố gắng lưu vị trí hiện tại để lần chạy sau tiếp tục.

```powershell
# Tự động tiếp tục từ checkpoint tương thích có global step lớn nhất
python -m src.train_transformer --resume auto

# Bắt đầu một lượt mới, không khôi phục checkpoint cũ
python -m src.train_transformer --resume none
```

Checkpoint chỉ được dùng khi các tham số huấn luyện giống nhau. `--resume none` luôn bắt đầu lượt mới; sau khi dừng run đó, bỏ `--resume none` hoặc dùng `--resume auto` để tiếp tục. Tự động chọn checkpoint tương thích có global step lớn nhất qua các run, không chỉ run được tạo gần đây nhất. Có thể chỉ định tệp checkpoint cụ thể bằng `--resume "models/xlmr_checkpoints/run-.../checkpoint-....pt"`. Nếu đang chạy thử với `--max-train-samples`/`--max-eval-samples` rồi chuyển sang toàn bộ dữ liệu, hãy bắt đầu lượt mới bằng `--resume none`. Việc chọn mô hình và các thử nghiệm chỉ dùng validation; lệnh train không tính metric trên tập test.

### Thử nghiệm cấu hình

Thử một thay đổi tại một thời điểm, dùng cùng tập validation và cùng số epoch:

```powershell
# Kiểm tra cắt câu và thực thể ở max_length 128/192/256 trước khi train
python -m src.analyze_lengths --split validation --max-lengths 128 192 256

# Rank 16, alpha 32, LR giữ 2e-5
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --lora-rank 16 --lora-alpha 32 --resume none --no-promote

# Giữ rank/alpha ở 16/32, chỉ đổi LR thành 1e-5
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 1e-5 --lora-rank 16 --lora-alpha 32 --resume none --no-promote

# Thử LoRA rank 32, alpha 64
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --lora-rank 32 --lora-alpha 64 --resume none --no-promote

# So sánh max_length 192 và 256 sau khi đọc validation_length_profile.json
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 192 --learning-rate 2e-5 --lora-rank 8 --lora-alpha 16 --resume none --no-promote
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 256 --learning-rate 2e-5 --lora-rank 8 --lora-alpha 16 --resume none --no-promote

# Thử tăng trọng số ORG có kiểm soát; so sánh validation với weight mặc định 1.0
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --lora-rank 8 --lora-alpha 16 --org-loss-weight 1.5 --resume none --no-promote
```

Mỗi lượt trên là một cấu hình độc lập; `--resume none` tránh nạp checkpoint của cấu hình khác. Giữ cố định seed, tập dữ liệu và effective batch size khi so sánh. Dùng `--include-phoner-covid` chỉ khi muốn kiểm tra có chủ đích ảnh hưởng của nguồn dữ liệu này, và bật cùng cờ cho các cấu hình đem so sánh. Chỉ giữ cấu hình thay đổi nào thực sự cải thiện Validation F1 (đồng thời kiểm tra F1 từng loại, nhất là ORG).

### Chẩn đoán trước khi huấn luyện lại

Lấy tối đa 200 lỗi ở Validation, chia đều theo vòng giữa False Negative, False Positive, Boundary Error và Classification Error. Báo cáo giữ câu, span nhãn thật/span dự đoán và cờ riêng cho sai ranh giới/loại:

```powershell
python -m src.evaluate_transformer --model-dir models/xlmr_lora --split validation --batch-size 1 --error-analysis --error-limit 200 --output results/xlmr_validation_analysis.json --error-output results/xlmr_validation_errors.json
```

Kiểm toán nhãn BIO, đếm thực thể nhiều token và liệt kê các surface được gán nhiều loại để xem thủ công (khác loại không tự động đồng nghĩa với nhãn sai):

```powershell
python -m src.audit_dataset
```

Lệnh kiểm toán chỉ phân tích train/validation; không dùng Test để sửa mô hình hoặc dữ liệu. Có thể thêm `--include-phoner-covid` để kiểm tra tập train đã gộp.

### Kết quả chẩn đoán và baseline hiện tại

Adapter LoRA hiện được chọn có rank 16/alpha 32, LR `2e-5`, 5 epoch, huấn luyện trên 20.000 câu WikiANN train. Validation F1 (BIO-constrained) là **0.8233**; PER **0.8662**, LOC **0.8382**, ORG **0.7619**. Phân tích mới của adapter này đếm 921 lỗi phân loại, 680 lỗi ranh giới, 261 false negatives và 541 false positives. Mẫu 200 lỗi cân bằng 50/nhóm; nhầm ORG→LOC xuất hiện 14/50 lỗi phân loại trong mẫu. Đây là lỗi dự đoán so với nhãn WikiANN, chưa xác minh nhãn WikiANN là ground truth.

Kiểm toán Train/Validation ghi nhận 0 câu BIO không hợp lệ. Các surface nhiều loại (41 ở Train, 15 ở Validation) và entity ORG chỉ gồm chữ số (76/7.364 = **1,03%** Train; 30/3.621 = **0,83%** Validation) là **ứng viên cần xem thủ công**, không phải số lỗi nhãn đã xác minh. Có thể mở `results/data_quality_audit.json` để xem từng entity cùng ngữ cảnh. Ở Validation, max length 128 chỉ cắt một câu, không mất token thuộc entity; ở 192/256 không có câu bị cắt. Vì vậy chưa có bằng chứng tăng max length sẽ cải thiện đáng kể trên split này.

`results/xlmr_final_test.json` là kết quả Test cũ của cấu hình rank 8, không phải kết quả Test cho adapter rank 16 hiện hành. Không dùng nó để khẳng định hiệu năng Test của baseline mới; do Test đã được xem trước đó, mọi lần chạy lại chỉ nên được ghi rõ là đánh giá tham khảo.

### Fine-tuning toàn bộ XLM-R

Chế độ này có sẵn để chạy trên GPU phù hợp:

```powershell
python -m src.train_transformer --fine-tuning full --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --resume none
```

Full fine-tuning cần nhiều VRAM; chương trình chủ động từ chối GPU dưới 16 GiB. Máy RTX 3050 4 GiB hiện tại không phù hợp. Hãy chạy trên GPU lớn hơn; không nên cố khởi chạy full fine-tuning trên GPU này. Kết quả LoRA và full fine-tuning được lưu theo cấu hình riêng và suy luận/đánh giá đọc loại mô hình từ `training_config.json`.

### Đánh giá Validation và Test

Chạy trên validation để đo argmax so với BIO-constrained và F1 từng loại:

```powershell
python -m src.evaluate_transformer --model-dir models/xlmr_lora --split validation
```

Chỉ sau khi chọn adapter theo Validation F1, chạy test cuối đúng một lần:

```powershell
python -m src.evaluate_transformer --model-dir models/xlmr_lora --split test
python -m src.evaluate_crf
```

Các lệnh từ chối ghi đè báo cáo test đã có nếu không truyền `--overwrite`. Muốn đánh giá một ứng viên XLM-R riêng, truyền thư mục tương ứng dưới `models/xlmr_lora_runs/<config-hash>`. Báo cáo XLM-R gồm metric raw argmax, metric BIO-constrained và Precision/Recall/F1 từng loại; báo cáo cuối lần lượt nằm ở `results/xlmr_final_test.json` và `results/crf_final_test.json`.

Adapter LoRA hiện hành được lưu ở `models/xlmr_lora/`.

### Quy tắc đánh giá

Precision, Recall và F1 được tính ở mức thực thể bằng `seqeval` (strict IOB2). Một thực thể chỉ đúng nếu đúng loại và toàn bộ ranh giới. Viterbi decoder cấm `I-TYPE` ở đầu câu và chỉ cho phép `I-TYPE` sau `B-TYPE`/`I-TYPE` cùng loại. Các vị trí special-token, padding và subtoken không mang nhãn (`-100`) bị loại trước khi giải mã. Mỗi epoch báo cáo cả argmax và constrained decoding để đo trực tiếp mức ảnh hưởng của decoder. Tập test chỉ được đánh giá sau khi chọn mô hình bằng validation.

## 5. Demo highlight

Sau khi đã huấn luyện ít nhất một mô hình:

```powershell
streamlit run app.py
```

Demo mặc định chọn CRF vì Validation entity F1 hiện cao hơn XLM-R trên cùng split WikiANN (`0.8497` so với `0.8233`); có thể chọn XLM-R trong danh sách để so sánh. Nhập văn bản tiếng Việt và bấm **Nhận diện**. Demo dùng regex đơn giản để tách chuỗi thành các token cách nhau bởi khoảng trắng; đây là giới hạn của demo, không thay thế tiền xử lý chính thức của tập test.

## 6. Ghi kết quả vào báo cáo

Sau khi chạy xong, điền metric test từ `results/crf_final_test.json` và `results/xlmr_final_test.json` vào bảng dưới đây (không ghi kết quả giả định):

| Model | Precision | Recall | Entity F1 |
|---|---:|---:|---:|
| CRF | Chạy để điền | Chạy để điền | Chạy để điền |
| XLM-RoBERTa | Chạy để điền | Chạy để điền | Chạy để điền |

### Phân tích lỗi

Khi có kết quả, kiểm tra ví dụ từ `test` mà mô hình bỏ sót hoặc nhận sai ranh giới/loại thực thể. Ghi ít nhất một vài trường hợp thực tế, nguyên nhân có thể, và lưu ý nhãn tự động của WikiANN có thể nhiễu. Không dùng test để điều chỉnh hyperparameter.

## 7. Cấu trúc

```text
src/
  common.py             Đọc dữ liệu, nhãn và metric dùng chung
  check_data.py         Thống kê và kiểm tra dữ liệu
  train_crf.py          Huấn luyện baseline CRF
  train_transformer.py  Fine-tune XLM-RoBERTa
  decoding.py           Giải mã BIO hợp lệ bằng Viterbi
  evaluate_crf.py       Đánh giá CRF trên test cuối
  evaluate_transformer.py  Đánh giá XLM-R trên validation/test
  error_analysis.py     Phân loại và lấy mẫu lỗi theo span thực thể
  audit_dataset.py      Kiểm toán nhãn BIO và tính nhất quán surface
  analyze_lengths.py    Đo cắt câu và thực thể theo max length
  evaluation.py         Đánh giá chung và báo cáo metric
  inference.py          Dự đoán và chuyển nhãn BIO thành span
app.py                  Demo Streamlit
```

## 8. Trích dẫn

Trích dẫn dataset WikiANN/multi-lingual NER theo thông tin tại dataset card và bài báo nguồn của dataset. Đồng thời trích dẫn model XLM-RoBERTa nếu sử dụng. Ghi ngày tải dataset, phiên bản thư viện, tham số huấn luyện, seed và kết quả thực nghiệm trong báo cáo để có thể tái lập.
