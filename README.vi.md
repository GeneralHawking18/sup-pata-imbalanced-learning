# PATA và Sup-PATA: prototype few-shot cho phân loại ảnh mất cân bằng

[English](README.md)

Đây là mã nguồn phần phân loại trong đồ án tốt nghiệp của tôi, *Handling imbalancing
problem in real-world image dataset* (Trường Công nghệ Thông tin và Truyền thông, Đại học
Bách khoa Hà Nội, 2024). Tôi thực hiện đồ án tại lab BKAI, dưới sự hướng dẫn của TS. Dang
Tuan Linh.

Đồ án đề xuất hai cách huấn luyện bộ phân loại ảnh trên dữ liệu đuôi dài (long-tail):

- **PATA** (ProtoNet with ATtention and Aligner)
- **Sup-PATA** (Supervised ProtoNet with Perceiver ATtention & Aligner)

Toàn bộ mã ban đầu nằm trong một notebook Kaggle. Notebook này được giữ nguyên, chỉ xoá
output, ở [`notebooks/longtail-learning-new.ipynb`](notebooks/longtail-learning-new.ipynb).
`src/sup_pata` là notebook đó tách thành các module. Tôi chép nguyên các cell và chỉ sửa
những chỗ cần để chạy được ngoài Kaggle. Đầu mỗi module có ghi những gì đã sửa. Mục
[Những gì đã đổi khi chuyển mã](#những-gì-đã-đổi-khi-chuyển-mã) nói rõ chỗ nào mã khác
với đồ án; nên đọc mục đó trước khi so sánh số liệu.

## Bài toán

Trong một bộ dữ liệu đuôi dài, vài lớp chiếm phần lớn số ảnh. Huấn luyện theo cách thông
thường thì mô hình làm tốt ở các lớp đầu (head) và kém ở các lớp hiếm. Đồ án dùng một bộ
ảnh xe máy lấy từ camera giao thông. Hai trong năm lớp của nó mỗi lớp chiếm chưa tới 2%
tập huấn luyện: 714 và 69 ảnh, so với khoảng 10.000 ảnh ở mỗi lớp lớn. Cách xử lý quen
thuộc là đánh trọng số cho hàm loss, nhưng cách đó không hợp với prototypical network, vì
logit ở đây tính từ khoảng cách. Vì vậy cả hai phương pháp đều huấn luyện theo **episode
few-shot cân bằng lớp**: mỗi bước lấy N lớp, mỗi lớp K ảnh support và Q ảnh query, bất kể
kích thước lớp. Trên nền đó có thêm ba thành phần:

1. **Attention thay cho phép lấy trung bình** khi tạo prototype của lớp từ tập support.
2. **Linear aligner**: một lớp tuyến tính trên đặc trưng của encoder, huấn luyện bằng
   cross-entropy theo nhãn toàn cục. Nó là một đầu phân loại thông thường thứ hai, chạy
   song song với đầu prototype (học đa nhiệm).
3. **Tự giám sát VICReg** trên hai phiên bản tăng cường của mỗi ảnh (bỏ expander), cùng
   **label smoothing** cho loss của đầu prototype.

Hàm loss khi huấn luyện:

```math
\mathcal{L} = \lambda\,\mathcal{L}_{\mathrm{proto}} + \phi\,\mathcal{L}_{\mathrm{VICReg}} + \sigma\,\mathcal{L}_{\mathrm{align}}
```

$`\mathcal{L}_{\mathrm{proto}}`$ là cross-entropy có label smoothing trên logit prototype,
$`\mathcal{L}_{\mathrm{VICReg}}`$ là loss tự giám sát, và $`\mathcal{L}_{\mathrm{align}}`$ là cross-entropy
trên logit của aligner.

Toàn bộ quy trình trong đồ án (thu thập dữ liệu, gán nhãn, và một backbone có gắn module
xử lý mất cân bằng tháo rời được):

![Quy trình của đồ án](docs/figures/overview-flow.png)

## Phương pháp

### PATA: attention trong từng task trên tập support

![PATA attention](docs/figures/pata-attention.png)

Với mỗi lớp k trong episode, đặc trưng của ảnh query attend tới K đặc trưng support của
lớp đó, cho ra một prototype riêng cho từng cặp (query, lớp):

```math
\begin{aligned}
\mathbf{Q} &= \mathbf{z}_{q}\,\mathbf{W}_Q^{\top} + \mathbf{b}_Q, \qquad
\mathbf{K}^{(k)} = \mathbf{z}_{sp}^{(k)}\,\mathbf{W}_K^{\top}, \qquad
\mathbf{V}^{(k)} = \mathbf{z}_{sp}^{(k)}\,\mathbf{W}_V^{\top} \\[6pt]
\mathbf{A}^{(k)} &= \mathrm{softmax}\!\left(\mathbf{Q}\,{\mathbf{K}^{(k)}}^{\top}\right), \qquad
\mathbf{P}^{(k)} = \frac{\mathbf{A}^{(k)}\,\mathbf{V}^{(k)}}{\sqrt{d}} \\[6pt]
\mathrm{logit}_{i,k} &= -\left\lVert \mathbf{Q}_i - \mathbf{P}^{(k)}_i \right\rVert_2
\end{aligned}
```

Trong đó $`\mathbf{z}_q`$ là đặc trưng của các ảnh query (mỗi hàng một ảnh), $`\mathbf{z}_{sp}^{(k)}`$ là đặc
trưng support của lớp $`k`$, và $`d`$ là số chiều đặc trưng. $`\mathbf{A}^{(k)}`$ có mỗi hàng ứng với một query,
mỗi cột ứng với một ảnh support. $`\mathbf{P}^{(k)}_i`$ là prototype của lớp $`k`$ dành cho query $`i`$.
Trong code, lớp key và value còn có thêm bias mà đồ án không viết ra.

Mã: `sup_pata.models.pata` (`CrossAttention`, `PATA`). Khi suy luận, đồ án giữ lại module
attention và dùng một tập support nhỏ.

### Sup-PATA: prototype của lớp được học qua Perceiver resampler

![Sup-PATA attention](docs/figures/sup-pata-attention.png)

PATA cần tập support lúc kiểm tra, và kết quả phụ thuộc vào việc chọn ảnh support nào.
Sup-PATA giữ một vector ẩn (latent) đã học cho mỗi lớp (`latent_sp_features`, kích thước
`num_classes x d`). Trong mỗi episode, một Perceiver resampler (như trong Flamingo) cho các
latent của lớp attend tới đặc trưng support của episode và tới nhau. Kết quả thay cho các
latent đang lưu, và ảnh query được phân loại theo khoảng cách tới chúng. Trong phiên bản
của đồ án, một mask theo nhãn support giới hạn mỗi latent chỉ nhìn các mẫu support cùng
lớp.

![Sup-PATA khi suy luận](docs/figures/sup-pata-inference.png)

Khi suy luận chỉ cần encoder và các latent của lớp đã lưu. Có thể bỏ Perceiver, aligner
và phần VICReg.

Tuy vậy, trong mã, các config đi kèm đánh giá bằng đầu aligner, giống bước validation
của notebook. `eval_head: proto` cho cách dự đoán theo khoảng cách tới các latent như
trong hình. Xem thêm ghi chú về gradient của Perceiver ở dưới.

Mã: `sup_pata.models.protonet.PrototypicalNetworks` (cũng được export với tên `SupPATA`)
và `sup_pata.models.attention`.

### Các phần dùng chung

| Thành phần | Mã |
| --- | --- |
| Sampler episode N-way K-shot | `sup_pata.data.sampler.TaskSampler` (chỉnh từ easyfsl) |
| Tăng cường kép cho VICReg | `sup_pata.data.transforms` (`VICreg_LowTransform` theo bảng trong đồ án, `VICreg_MediumTransform` dùng cho CIFAR) |
| Loss VICReg (không có expander) | `sup_pata.losses.VICregLoss` |
| Baseline (encoder + đầu MLP, mini-batch thường) | `sup_pata.models.typical.TypicalModel` |
| Độ đo (accuracy, macro-F1, balanced accuracy, G-Mean, head/mid/tail) | `sup_pata.metrics.evaluate` |
| Encoder | ResNet-32 cho CIFAR (có `NormedLinear` của LDAM), ResNet-18 và ConvNeXt-T của torchvision, ConvNeXt-V2 và CLIP ViT-B/32 của timm |

## Cấu trúc thư mục

```
configs/                 mỗi thí nghiệm một file YAML (khoá giống dict configs trong notebook)
docs/figures/            hình minh hoạ phương pháp, lấy từ đồ án
notebooks/               notebook Kaggle gốc, đã xoá output
scripts/strip_notebook.py
src/sup_pata/
  data/                  dataset (CIFAR-LT, Motorbike, NAVER, ImageNet-LT), transform, sampler, data module
  models/                encoder, attention, pata.py, protonet.py (Sup-PATA), typical.py (baseline)
  losses.py metrics.py scheduler.py config.py
  train.py evaluate.py   lệnh chạy
tests/                   test chạy trên CPU, không tải dữ liệu
```

## Cài đặt

Cần Python 3.10 hoặc 3.11 và [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # các thư viện chính
uv sync --extra hf      # tuỳ chọn: encoder CLIP của Hugging Face và bản CIFAR-10-LT trên HF
```

## Chạy

```bash
# Sup-PATA trên CIFAR-10-LT (tỉ lệ mất cân bằng 0.01); CIFAR-10 được tải về ./data
uv run python -m sup_pata.train --config configs/cifar10_lt_sup_pata.yaml

# ghi đè giá trị bất kỳ từ dòng lệnh
uv run python -m sup_pata.train --config configs/cifar10_lt_pata.yaml \
    --set trainer.max_epochs=3 --set trainer.accelerator=mps

# đánh giá một checkpoint trên tập test
uv run python -m sup_pata.evaluate --config configs/cifar10_lt_sup_pata.yaml \
    --ckpt checkpoints/cifar10_lt_sup_pata/last.ckpt
```

Các file config:

| File | Nội dung |
| --- | --- |
| `cifar10_lt_sup_pata.yaml` | Sup-PATA, giá trị lấy từ lần chạy cuối của notebook (cell 42) |
| `cifar10_lt_pata.yaml` | PATA với cùng thiết lập, trừ `lambda_supervised: 1` (để 0 thì attention không nhận gradient) |
| `cifar10_lt_baseline.yaml` | ResNet-32 + MLP, huấn luyện thường (không phải thí nghiệm trong đồ án) |
| `motorbike_sup_pata.yaml`, `motorbike_pata.yaml` | Theo bảng siêu tham số trong đồ án: ResNet-18, 224 px, 4-way 5-shot 10-query, 500 episode, Adam 1e-4, lambda 1, phi 0.5, sigma 1, label smoothing 0.15 |
| `motorbike_baseline.yaml` | Baseline ResNet-18 + MLP |

Log TensorBoard nằm trong `logs/`, checkpoint trong `checkpoints/`. Sau khi huấn luyện,
độ đo trên tập test được ghi ra `logs/<name>/version_*/test_metrics.json`. Trên máy Apple
silicon, nên đặt `PYTORCH_ENABLE_MPS_FALLBACK=1` phòng khi MPS thiếu toán tử nào đó.

Encoder CIFAR đã huấn luyện sẵn: lần chạy cuối của notebook nạp một checkpoint ResNet-32
LDAM-DRW từ một model Kaggle riêng tư rồi đóng băng nó. File đó không có trong repo. Nếu
bạn có, đặt `encoder.weights: path/to/best_model.pth` và `encoder.freeze: true`.

## Test

```bash
uv run pytest
```

Các test chạy trên CPU trong vài giây. Chúng kiểm tra kích thước đầu ra và mask của
Perceiver và cross-attention, và sampler: episode N-way K-shot kèm query, nhãn trong
episode ánh xạ đúng về nhãn của dataset, có và không có hai view VICReg. Ngoài ra còn so
`evaluate` với scikit-learn, chạy thử hai bước huấn luyện PATA, Sup-PATA và baseline trên
tensor ngẫu nhiên, nạp tất cả các config, và chạy trọn `train` rồi `evaluate` với từng
config Motorbike trên một bộ dữ liệu giả rất nhỏ có cùng cấu trúc thư mục.

## Dữ liệu

**CIFAR-10-LT / CIFAR-100-LT.** Hai bộ này dựng từ CIFAR của torchvision theo phân bố mũ
quen thuộc (Cao và cộng sự, 2019). Với tỉ lệ 0.01, CIFAR-10-LT giữ
[5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50] ảnh huấn luyện cho mỗi lớp. Tập test
vẫn cân bằng. Dữ liệu được tải tự động.

**Bộ Motorbike (không kèm theo).** Bộ này do một nhóm khác ở BKAI thu thập và gán nhãn từ
camera giám sát và camera giao thông. Tôi không có quyền công bố nó. Nếu bạn được cấp quyền
truy cập, hãy xếp dữ liệu như sau rồi đặt `data.root`:

```
motorbike/
  train/1/*.jpg ... train/5/*.jpg
  val/1/*.jpg   ... val/5/*.jpg
  test/1/*.jpg  ... test/5/*.jpg
```

Tên thư mục là lớp 1 đến 5: xe máy có biển số, các loại xe máy, xe máy điện, xe phân khối
lớn, và các loại khác. Chúng được đổi thành nhãn 0 đến 4. Số ảnh mỗi tập theo đồ án:

| Tập | 1 | 2 | 3 | 4 | 5 | Tổng các cột | "Total" trong bảng của đồ án |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 9071 | 9930 | 714 | 69 | 10411 | 30195 | 40725 |
| val | 2591 | 2837 | 204 | 19 | 2974 | 8625 | 9725 |
| test | 1297 | 1419 | 103 | 11 | 1488 | 4318 | 5318 |

Số ảnh theo từng lớp khớp với những gì notebook in ra cho các thư mục đã gán nhãn. Cột
"Total" trong đồ án lớn hơn, và tỉ lệ phần trăm trong đồ án được tính theo cột đó.

**Bộ NAVER (không kèm theo).** Bộ này thuộc về NAVER Corporation và được chia sẻ trong một
dự án hợp tác với Đại học Bách khoa Hà Nội. Notebook có sẵn loader (`Naver2Dataset`): nó
làm tròn điểm ý kiến trung bình (MOS) thành lớp từ 0 đến 4. Cấu trúc cần có:

```
naver/
  annotations/distributions_sets.csv   # các cột: image_name, MOS, set (train / val / test)
  images/<image_name>
```

**ImageNet-LT.** `ImageNetLTDataset` đọc các file chia tập chuẩn
`ImageNet_LT_{train,val,test}.txt` (`dataset.kwargs.label_path`) và thư mục ảnh `CLS-LOC`
của ILSVRC2012 (`data.root`).

## Kết quả

### Theo đồ án (phân loại Motorbike, ảnh 224x224)

Các số liệu dưới đây lấy từ Chương 5 của đồ án. Chúng được chạy trên Kaggle (P100) bằng
các phiên bản cũ hơn của notebook. Repo này không tái lập được chúng, vì bộ dữ liệu không
công khai và trạng thái notebook ứng với từng dòng không còn được lưu.

Thí nghiệm 1 (tập support 5-shot). Chú thích bảng trong đồ án ghi "PATA và Sup-PATA",
nhưng các dòng thực ra là ProtoNet và Sup-PATA:

| Mô hình | Accuracy | Macro-F1 |
| --- | --- | --- |
| ProtoNet | 0.723 | 0.560 |
| Sup-PATA | **0.767** | **0.653** |

Thí nghiệm 2, so với decoupling (Kang và cộng sự, 2020):

| Mô hình | Accuracy | Macro-F1 | Bal-Acc |
| --- | --- | --- | --- |
| Decoupling + cRT | 0.773 | 0.651 | 0.641 |
| PATA | **0.781** | **0.684** | **0.683** |

Thí nghiệm 3, ablation của PATA. Baseline là ResNet-18 + MLP. FSL = episode few-shot,
LS = label smoothing, SSL = VICReg. Đồ án gạch chân giá trị tốt thứ hai; ở đây giá trị đó
được in nghiêng.

| Mô hình | Accuracy | Macro-F1 | Bal-Acc | G-Mean |
| --- | --- | --- | --- | --- |
| Baseline | 0.764 | 0.592 | 0.583 | 0.0 |
| Decoupling cRT | 0.773 | 0.651 | 0.641 | 0.242 |
| FSL | 0.767 | 0.627 | 0.625 | 0.169 |
| FSL + LS | *0.780* | 0.643 | 0.651 | *0.251* |
| FSL + LS + SSL | 0.776 | *0.666* | 0.634 | 0.266 |
| FSL + LS + SSL + Aligner | **0.781** | **0.684** | **0.683** | **0.347** |

(Đồ án đánh dấu 0.251 là G-Mean tốt thứ hai dù 0.266 cao hơn. Bảng được chép đúng như bản
in.)

### Hồi quy chất lượng ảnh NAVER (chỉ có trong đồ án, mã không nằm trong repo này)

Đồ án còn một phần hồi quy trên bộ NAVER: encoder ảnh của CLIP với đầu MLP có kết nối
residual, kèm LDS và FDS (Yang và cộng sự, 2021). Mã phần này không nằm trong notebook và
không có trong repo. Bảng dưới đây là kết quả báo cáo trong đồ án (MAE, càng thấp càng tốt;
MAE3 và MAE4 tính cho các mức điểm hiếm 3 và 4):

| Mô hình | MAE | MAE3 | MAE4 | MAE 3&4 |
| --- | --- | --- | --- | --- |
| NIMA | 0.44 | 0.95 | 1.75 | 0.96 |
| HyperIQA | 0.39 | 1.12 | 1.79 | 1.45 |
| GraphIQA | 0.48 | 1.01 | 1.69 | 1.02 |
| ConvNeXt | 0.38 | 0.63 | 1.18 | 0.64 |
| ConvNeXt x CLIP | **0.36** | 0.86 | 1.54 | 0.87 |
| CLIP | 0.37 | 1.01 | 1.45 | 1.02 |
| CLIP + LDS | 0.38 | 0.43 | 0.93 | 0.44 |
| CLIP + LDS + FDS | 0.38 | **0.34** | **0.59** | **0.35** |

### Lần chạy cuối được lưu trong notebook (CIFAR-10-LT, tỉ lệ 0.01)

Đây là output còn lưu trong notebook (cell 44), dùng config Sup-PATA giống
`configs/cifar10_lt_sup_pata.yaml`, 20 epoch, mỗi epoch 200 episode, trên GPU của Kaggle:

| Epoch | Accuracy | Macro-F1 | Accuracy head / mid / tail |
| --- | --- | --- | --- |
| 0 | 0.736 | | |
| tốt nhất (13) | 0.754 | | |
| cuối (19) | 0.751 | 0.751 | 0.80 / 0.71 / 0.75 |

Cách đọc số này: encoder là ResNet-32 LDAM-DRW đã huấn luyện sẵn và bị **đóng băng**,
`lambda_supervised` bằng 0. Dự đoán lấy từ đầu aligner, và "validation" chính là tập test
của CIFAR-10, cũng là tập dùng để chọn checkpoint. Vì vậy con số này chủ yếu phản ánh một
đầu tuyến tính trên một backbone long-tail mạnh đã huấn luyện sẵn. Nó không phải một phép
đo sạch cho Sup-PATA.

### Lần chạy thử trong repo này

Đây chỉ là một lần chạy ngắn trên laptop để xác nhận toàn bộ quy trình chạy được từ đầu
đến cuối. Nó **không phải là tái lập** bất kỳ kết quả nào ở trên. Thiết lập: CIFAR-10-LT
(tỉ lệ 0.01, seed 0), ResNet-32 huấn luyện **từ đầu** (không có trọng số huấn luyện sẵn),
**3 epoch**, Apple M1 Max (MPS), các thiết lập khác giữ nguyên như trong config. Mỗi
epoch few-shot (200 episode) mất khoảng 35 đến 40 giây. Độ đo tính trên tập test cân bằng
của CIFAR-10, với trọng số cuối cùng.

| Config | Accuracy | Macro-F1 | Accuracy head / mid / tail |
| --- | --- | --- | --- |
| `cifar10_lt_sup_pata.yaml` | 0.536 | 0.534 | 0.71 / 0.49 / 0.42 |
| `cifar10_lt_pata.yaml` | 0.512 | 0.501 | 0.72 / 0.45 / 0.39 |
| `cifar10_lt_baseline.yaml` | 0.280 | 0.164 | 0.83 / 0.08 / 0.00 |

Cả hai dòng few-shot đều là dự đoán của đầu aligner (`eval_head: aligner`). Vì vậy
khoảng cách so với baseline chủ yếu đến từ việc lấy mẫu episode cân bằng lớp cộng với
aligner, không phải từ các module attention. Ba epoch cũng quá ngắn để xếp hạng các
phương pháp. Baseline cũng có số bước cập nhật khác
(3 x 97 batch, so với 3 x 200 episode của các mô hình few-shot). Chạy `sup_pata.evaluate`
trên `last.ckpt` đã lưu cho ra đúng các số của Sup-PATA.

Lệnh chạy:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -m sup_pata.train \
    --config configs/cifar10_lt_sup_pata.yaml \
    --set trainer.max_epochs=3 --set trainer.accelerator=mps \
    --set data.datamodule.train_num_workers=4
```

## Những gì đã đổi khi chuyển mã

Đây là các thay đổi cần để chạy ngoài Kaggle. Chi tiết nằm trong docstring của từng module.

- Những chỗ ghi cứng `'cuda'` giờ dùng device của module. Biến toàn cục `model` trong
  `configure_optimizers` đổi thành `self`. Các biến toàn cục của notebook (`img_size`,
  lớp dataset) giờ là tham số hoặc giá trị trong config.
- Các data module trước đây kế thừa `LightningModule`, giờ là `LightningDataModule`. Số
  worker lấy từ config. `get_labels` thành method của dataset thay vì lambda, để pickle
  được trên macOS.
- `test_step` và `predict_step` của Sup-PATA và `test_step` của baseline bị lỗi (argmax
  trên tuple, biến `yhat` chưa định nghĩa). Giờ chúng làm giống `validation_step`.
- `evaluate` có thể bỏ qua phần chia head/mid/tail vốn chỉ dành cho CIFAR
  (`dataset_type: null`).
- Tham số khởi tạo `val_dataloader` không còn được lưu vào model, vì nó che mất hook cùng
  tên của Lightning.
- Hai biến thể từng nằm trong comment hoặc docstring của notebook giờ thành tuỳ chọn:
  `eval_head` (`aligner` là dòng đang chạy, `proto`, `mix`) và `label_mask` (mask theo
  nhãn support như hình trong đồ án).
- Không chuyển sang: hai lớp `VICreg_Dataset` và `MotorVICreg_Dataset` (lỗi sẵn và không
  được dùng, vì hai view đã do transform tạo ra), hàm `weights_init` và import
  `CLIPProcessor` không dùng trong cell huấn luyện, bản trùng của `calculate_errors` và
  `IMBALANCECIFAR10.cal`, cùng các cell nháp (cài pip, in thử, `rm` thư mục checkpoint
  trên Kaggle, thử nghiệm gradient hook).
- **PATA được dựng lại.** Notebook chỉ có một cell `CrossAttention` viết dở, không chạy
  được. `models/pata.py` hoàn thiện cell đó theo thuật toán trong đồ án. Đây không phải mã
  đã tạo ra các dòng PATA ở trên.

Những đặc điểm sau của mã notebook được giữ nguyên, vì sửa chúng sẽ làm thay đổi phương
pháp:

- Trong `forward` của Sup-PATA, output của Perceiver được chép vào
  `latent_sp_features.data`. Vì vậy loss prototype cập nhật các latent đang lưu nhưng
  không bao giờ đi tới trọng số của Perceiver. Test
  `test_perceiver_gets_no_gradient_from_proto_loss` ghi lại điều này. Không loss nào khác
  chạm tới Perceiver, nên nó giữ nguyên trọng số khởi tạo ngẫu nhiên.
- `make_mask` đang chạy trả về mask toàn số 1. Mask theo nhãn support mô tả trong đồ án là
  tuỳ chọn `label_mask: true`.
- Aligner được huấn luyện bằng cross-entropy thường. Trọng số nghịch đảo tần suất có được
  tính nhưng không được truyền vào, dù đồ án mô tả CE có trọng số.
- Adaptive gradient clipping có được định nghĩa nhưng `on_after_backward` không làm gì.
  Lịch `cum_alpha` chỉ có tác dụng khi `label_mask: true`.
- Optimizer ghi cứng là SGD (lr 0.1, có warm-up) và bỏ qua `model.lr`. Bảng trong đồ án ghi
  Adam với lr 1e-4. Config CIFAR giữ SGD, config Motorbike dùng Adam.
- G-Mean tính bằng `sqrt(prod(recall từng lớp))`. Đồ án định nghĩa khác, nhưng cột G-Mean
  trong đồ án có vẻ được tính theo công thức này.

## Trích dẫn

```bibtex
@thesis{chung2024imbalanced,
  author = {Hoàng Anh Chung},
  title  = {Handling imbalancing problem in real-world image dataset},
  type   = {Bachelor's thesis},
  school = {Hanoi University of Science and Technology},
  year   = {2024},
  note   = {Supervisor: Dr. Dang Tuan Linh. Code: PATA and Sup-PATA}
}
```

## Lời cảm ơn

- TS. Dang Tuan Linh đã hướng dẫn đồ án, cùng lab BKAI, Đại học Bách khoa Hà Nội.
- NAVER Corporation đã cung cấp dữ liệu ảnh NAVER (dự án hợp tác với Đại học Bách khoa Hà
  Nội), và nhóm BKAI đã thu thập bộ Motorbike.
- Mã mà dự án này dựa vào: `TaskSampler` của easyfsl, ResNet cho CIFAR của Yerlan
  Idelbayev, `NormedLinear` và CIFAR long-tail của LDAM-DRW, perceiver resampler Flamingo
  của lucidrains, và VICReg (Bardes và cộng sự, 2022).

## Giấy phép

MIT, xem [LICENSE](LICENSE).

Mã của bên thứ ba có trong repo, theo giấy phép riêng của từng nguồn:

| Mã | Nguồn | Giấy phép |
| --- | --- | --- |
| `TaskSampler` (`data/sampler.py`) | easyfsl, Copyright (c) 2021 Sicara | MIT |
| ResNet cho CIFAR (`models/resnet_cifar.py`) | pytorch_resnet_cifar10, Copyright (c) 2018 Yerlan Idelbayev | BSD-2-Clause |
| `NormedLinear`, CIFAR long-tail (`models/resnet_cifar.py`, `data/cifar.py`) | LDAM-DRW, Copyright (c) 2019 Kaidi Cao | MIT |
| Perceiver resampler (`models/attention.py`) | flamingo-pytorch, Copyright (c) 2022 Phil Wang | MIT |
 Các hình trong `docs/figures` lấy từ đồ án. Các bộ dữ liệu
không thuộc phạm vi giấy phép này.
