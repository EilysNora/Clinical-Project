# Hướng dẫn cho thành viên nhóm: gán nhãn bước 2b và cấu trúc hóa bước 3 (shard)

Mỗi người chạy **một phần (shard)** của dữ liệu bằng **tài khoản Google và API key của chính mình**.
Không bao giờ gửi API key cho người khác, không commit file `.env`.

Nhóm có 5 shard: shard 0 là chủ repo, shard 1–4 là thành viên. Chủ repo sẽ báo cho bạn số shard `<i>` của bạn.

## 1. Cài đặt (một lần)

1. Cài **Python 3.11 trở lên** (python.org; khi cài trên Windows nhớ tick "Add python.exe to PATH").
   Kiểm tra: `python --version`.
2. Clone repo **riêng tư** (chủ repo cần thêm tài khoản GitHub của bạn làm collaborator trước):
   ```
   git clone https://github.com/EilysNora/MultiCare_multimodal.git
   cd MultiCare_multimodal
   git checkout pipeline-steps-1-3
   ```
   (Dùng nhánh mà chủ repo chỉ định; hiện tại là `pipeline-steps-1-3`.)
3. Tạo môi trường ảo và cài thư viện:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (macOS / Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
4. Tạo **Gemini API key của riêng bạn**: vào https://aistudio.google.com, đăng nhập bằng
   tài khoản Google của bạn, chọn **Get API key**, rồi **Create API key**. Dùng gói miễn phí,
   không cần bật thanh toán.
5. Tạo file `.env` ở thư mục gốc của repo, chỉ có một dòng:
   ```
   GEMINI_API_KEY=key_cua_ban
   ```
   File `.env` đã nằm trong `.gitignore`, nên sẽ không bị commit.
6. Đặt các file chủ repo gửi riêng cho bạn vào đúng vị trí:
   ```
   data/processed/step2/keyword_filtered.parquet
   data/processed/step2/v2/shards/done_snapshot.txt
   data/processed/step2/v2/shards/shard_config.json
   ```
   Lệnh tạo thư mục (Windows PowerShell): `mkdir data\processed\step2\v2\shards -Force`.
   File `data/processed/step2/v2/prompt_v2.txt` đã có sẵn trong repo; nếu chủ repo gửi kèm thì
   chép đè vào đúng chỗ đó. Dữ liệu này chỉ dùng cho dự án, không chia sẻ tiếp.

## 2. Chạy hằng ngày (sau 15:00 giờ Việt Nam)

Quota miễn phí của Gemini được đặt lại lúc 0:00 giờ Thái Bình Dương, tức 15:00 giờ Việt Nam
(14:00 vào mùa hè của Mỹ, khoảng tháng 3 đến tháng 11). Mỗi ngày, sau 15:00:

```
.venv\Scripts\activate
python scripts/step2b_llm_labels.py --shard-index <i> --num-shards 5
```

- Script tự dừng khi đã dùng 480 request trong ngày. Không cần sửa gì, ngày hôm sau chạy lại đúng lệnh trên.
- **Có thể chạy tiếp (resumable):** mỗi kết quả được ghi ngay vào file. Nếu bị dừng
  (Ctrl+C, mất mạng, tắt máy), cứ chạy lại lệnh; các case đã xong sẽ được bỏ qua, case bị lỗi sẽ được thử lại.
- Không sửa code hay `prompt_v2.txt`, và không đổi `--batch-size`. Script sẽ từ chối chạy nếu
  prompt, model, batch size hoặc file dữ liệu không đúng.

## 3. Xem tiến độ

- Trong lúc chạy, cứ 100 request script in một dòng `PROGRESS ...`. Cuối mỗi lần chạy có
  `DAILY SUMMARY`, gồm số case đã xong / tổng số và số ngày ước tính còn lại.
- Toàn bộ log nằm trong `data/processed/step2/v2/run_shard<i>.log`.
- Đếm số case đã gán nhãn (PowerShell):
  ```
  (Get-Content data\processed\step2\v2\labels_raw_shard<i>.jsonl | Measure-Object -Line).Lines
  ```
  So với số case của shard bạn trong `shard_config.json` (mục `shard_sizes`, khoảng 5.400 case,
  tức khoảng 2–3 ngày chạy).

## 4. Gửi kết quả

Khi chủ repo yêu cầu, chỉ gửi **một file**:
`data/processed/step2/v2/labels_raw_shard<i>.jsonl`.
Không gửi `.env`. Gửi file nhiều lần cũng không sao: khi gộp, chủ repo sẽ kiểm tra và bỏ qua các case đã gộp trước đó.

## Bước 3: cấu trúc hóa case (shard, từ ngày chủ repo báo)

Vẫn dùng repo, `.venv`, `.env` và API key như bước 2b. Nhóm có **4 shard**: shard 0 là chủ repo,
shard 1–3 là thành viên. Shard này **khác** shard của bước 2b, nên chủ repo sẽ báo lại số `<i>` của bạn.

1. Lấy code mới từ nhánh `main`:
   ```
   git checkout main
   git pull
   ```
2. Đặt các file chủ repo gửi vào đúng vị trí:
   ```
   data/processed/step3/structure_candidates.csv
   data/processed/step3/bulk/shards/shard_config.json
   ```
   `data/processed/step2/keyword_filtered.parquet` thì bạn đã có từ bước 2b. Prompt
   (`data/processed/step3/prompt_structure_v*.txt`) đã có sẵn trong repo.
   Lệnh tạo thư mục: `mkdir data\processed\step3\bulk\shards -Force`.
3. Kiểm tra trước, lệnh này không gọi API:
   ```
   python scripts/step3_structure_cases.py --shard-index <i> --num-shards 4 --dry_run
   ```
   Kết quả phải là `shard <i>/4: assigned ..., inputs OK`.
4. Chạy thử 5 case: thêm `--limit 5`. Sau đó, mỗi ngày sau 15:00 giờ Việt Nam, chạy:
   ```
   python scripts/step3_structure_cases.py --shard-index <i> --num-shards 4
   ```
   Mỗi request là một case. Một shard có khoảng 610–665 case, nên mất khoảng 2 ngày với
   480 request/ngày. Script tự dừng khi hết quota và chạy tiếp được: cứ chạy lại đúng lệnh trên,
   case đã xong sẽ được bỏ qua, case lỗi sẽ được thử lại. Log nằm ở
   `data/processed/step3/bulk/run_shard<i>.log`.
5. Gửi chủ repo **một file**: `data/processed/step3/bulk/structured_pass1_shard<i>.jsonl`.

**Người hỗ trợ shard 2 (sub-shard):** shard 2 được chia thành 4 sub-shard `j` = 0–3. Ngoài các file
ở bước 2, đặt thêm `data/processed/step3/bulk/shards/shard2_subs.json` (chủ repo gửi), rồi chạy:
```
python scripts/step3_structure_cases.py --shard-index 2 --num-shards 4 --sub-index <j> --num-subs 4 --dry_run
python scripts/step3_structure_cases.py --shard-index 2 --num-shards 4 --sub-index <j> --num-subs 4
```
Gửi chủ repo file `data/processed/step3/bulk/structured_pass1_shard2_sub<j>.jsonl`.

Script sẽ từ chối chạy nếu prompt, model, số shard, danh sách case hoặc nội dung case không khớp
với `shard_config.json`. Không sửa các file đó. Nếu gặp thông báo `prompt is not chosen yet`,
hãy xin chủ repo `shard_config.json` bản mới (chủ repo chọn prompt sau buổi pilot).

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| `GEMINI_API_KEY not found` | Kiểm tra file `.env` ở thư mục gốc repo |
| `sharding files missing` | Thiếu `done_snapshot.txt` / `shard_config.json` trong `data/processed/step2/v2/shards/` |
| `prompt ... differs` | Chạy `git pull`, hoặc xin lại `prompt_v2.txt` |
| `... is not the input file` | Sai file `keyword_filtered.parquet`; xin lại chủ repo |
| `Daily quota reached` | Bình thường: đã hết quota hôm nay, chạy lại sau 15:00 ngày mai |
| Bước 3: `shard_config.json missing` / `prompt is not chosen yet` | Xin chủ repo `data/processed/step3/bulk/shards/shard_config.json` (bản mới nhất) |
| Bước 3: `not the frozen candidate list` / `case texts differ` | Xin lại `structure_candidates.csv` / `keyword_filtered.parquet` |
