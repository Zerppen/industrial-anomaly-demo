# industrial-anomaly-demo

面向工业外观异常检测的可复现实验项目：使用 Amazon 官方 VisA 数据集和 [Anomalib](https://github.com/open-edge-platform/anomalib) 提供的 `anomalib.models.Patchcore` 模型，实现正常样本 Memory Bank 建库、图像级检测、像素级异常定位、混淆矩阵与热力图导出。项目提供面向 Apple Silicon 的 MPS 优先策略，并保留 CPU 回退。

> 这是研究/演示基线，不是经安全认证或生产验收的质检系统。部署前请在目标相机、光照、工艺和误检成本下独立验证阈值及性能。

## 功能

- 使用 VisA 官方 `1cls.csv` 划分：训练只读取正常样本；为阈值校准从正常训练图像中留出小部分。
- 直接使用 Anomalib 的 `Patchcore` / `PatchcoreModel` 执行特征提取、patch embedding、最近邻异常分数和 anomaly map 生成。
- 训练期逐批收集 Anomalib 的正常 patch embeddings，并用有界随机优先级 reservoir 保留 Memory Bank，避免将整个 VisA 类别的 embeddings 同时驻留内存；推理时由 Anomalib 模型计算异常分数和热力图。
- 输出图像级 ROC-AUC、Average Precision、Precision/Recall/F1 及混淆矩阵；输出像素级定位 ROC-AUC、Average Precision、Precision/Recall/F1 及混淆矩阵。
- 将输入图、异常分数热力图和叠加图保存为 PNG，并写出 JSON 指标文件。
- `device` 是实际模型计算设备：Apple Silicon 默认优先 MPS，显式 `--device cpu` 时在 CPU 上做特征提取和 PatchCore 最近邻计算；MPS 失败时可按类别回退 CPU。

## 环境

- Python 3.11+ (Anomalib 2.9.x runtime requirement)
- macOS：Apple Silicon 上建议安装支持 MPS 的 PyTorch/torchvision；其他平台使用 CPU 或 CUDA。
- 完整 VisA 压缩包较大，下载、解压前请准备足够磁盘空间。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

在 macOS 上也可使用 VS Code 已选择的 Python 环境。PyTorch 的 PyPI wheel 在受支持的 macOS、PyTorch 和 macOS 版本组合上提供 MPS；若 `auto` 未检测到 MPS，会自动选择 CPU。

## 下载和准备 VisA

```bash
bash scripts/download_visa.sh
```

脚本从 Amazon 官方 S3 下载 `VisA_20220922.tar`，从 Amazon Science `spot-diff` 仓库取得官方 `split_csv/1cls.csv`，然后生成项目所需布局：

```text
datasets/visa/1cls/<category>/
├── train/good/                 # 仅正常训练图像
├── test/good/                  # 正常测试图像
├── test/bad/                   # 异常测试图像
└── ground_truth/bad/           # 对应二值缺陷掩码
```

下载和解包位置默认位于 `datasets/visa/`，下载归档与生成数据均被 Git 忽略。可以通过环境变量 `DATA_DIR` 更改位置；`PYTHON` 可指定 Python 可执行文件。单类别转换也可以单独运行：

```bash
python scripts/prepare_visa.py \
  --source-root datasets/visa/raw/VisA \
  --split-file datasets/visa/split_csv/1cls.csv \
  --output-root datasets/visa/1cls \
  --categories candle
```

如果归档内部目录不是 `raw/VisA`，请将 `--source-root` 指向包含 `candle/`、`capsules/` 等类别目录的目录。默认类别列表为 `candle`、`capsules`、`cashew`、`chewinggum`、`fryum`、`macaroni1`、`macaroni2`、`pcb1`、`pcb2`、`pcb3`、`pcb4`、`pipe_fryum`。

## 训练

默认配置见 [configs/default.yaml](configs/default.yaml)。先在单个类别验证环境与数据，再训练全部类别：

```bash
python -m src.engine.trainer --category candle
python -m src.engine.trainer --category all
```

训练参数既可写在 [configs/default.yaml](configs/default.yaml)，也可通过 CLI 覆盖：

```bash
python -m src.engine.trainer --category candle --device mps \
  --batch-size 8 --workers 0 --img-size 256 --memory-bank-size 10000 --seed 42
```

支持 `--data`、`--device auto|mps|cpu|cuda`、`--batch-size`、`--workers`、`--img-size`、`--memory-bank-size`、`--seed` 和 `--config`。这些选项会覆盖 YAML 中对应设置，配置文件仍可作为可复现运行的默认记录。CPU 是 CPU 后端，并非 MPS：Apple Silicon 上 `auto` 通常选择 MPS；`--device cpu` 会强制使用 CPU。`--workers 0` 表示 DataLoader 在主进程加载数据，是 macOS 的稳定默认值，并不表示模型用 CPU 计算。

PatchCore 是无梯度的正常特征建库算法，没有反向传播或优化器 epoch 循环；训练只遍历训练集一遍，因此 `training.epochs` 固定为 `1`。CLI 接受 `--epochs 1` 以便明确流程，设置其他值会给出错误，而不会重复遍历并无意改变 Memory Bank 抽样分布。每个类别独立建库，模型和校准阈值写入 `outputs/checkpoints/<category>/patchcore.pt`，训练摘要写入同目录 `training.json`。首次使用 `pretrained: true` 时，torchvision 会下载 ResNet-18 ImageNet 权重；需网络可达或预先缓存权重。无网络时可将配置的 `model.pretrained` 设为 `false`，但这会改变特征质量和结果。

阈值从留出的正常校准样本计算：图像分数默认使用第 99 百分位数，像素分数默认使用第 99.5 百分位数。调节 `training.calibration_fraction`、`image_threshold_quantile`、`pixel_threshold_quantile` 前，应先保留独立验证集进行验证。

## 测试与可视化

```bash
python -m src.engine.evaluator --category candle --device mps --batch-size 4 --workers 0
python -m src.engine.evaluator --category all
```

每个类别生成：

```text
outputs/evaluations/<category>/
├── metrics.json
├── confusion_image.png
├── confusion_pixel.png
└── heatmaps/*.png
```

`metrics.json` 分别记录图像级和像素级 ROC-AUC、Average Precision、Precision、Recall、F1、所用阈值及 `[TN, FP; FN, TP]` 混淆矩阵。像素级指标默认在 `128 × 128` 网格上计算，以减小内存需求；模型热力图仍按输入图像尺寸输出。`evaluation.max_visualizations` 控制每类最多导出的可视化数，`pixel_metric_size` 可调整像素指标分辨率。

> 阈值只由训练集中的保留正常样本校准，不使用测试标签调阈值。不同类别之间的分数尺度不应直接比较。

## M5 Pro / 24 GB 内存建议

- 默认 `device: auto` 会优先选择可用的 MPS；`num_workers: 0`、`batch_size: 4` 和 `image_size: 256` 是稳妥起点。
- 默认 Memory Bank 上限为 10,000 个 patch；特征逐 batch 流过 Anomalib 模型，Memory Bank 位于所选计算设备。若系统内存紧张，可减少 `memory_bank_size`、`batch_size` 或 `image_size`。
- Anomalib PatchCore 对最近邻搜索分块，计算发生在所选 `device` 上。MPS 使用统一内存，因此应从小 batch 开始。层 `layer2`/`layer3` 的 patch 数随图像分辨率增长，256×256 是默认质量/资源折中。
- 此项目用 reservoir sampler 将整个类别的 embeddings 压缩成上限固定的均匀随机 patch 子集，再交给 Anomalib `PatchcoreModel` 的原生 Memory Bank、nearest-neighbor 和 anomaly-map 路径。此处的抽样策略不同于 Anomalib Lightning `Engine.fit()` 默认的 KCenterGreedy coreset；模型的特征与推理部分仍使用 Anomalib 官方实现。
- 若 MPS 算子或内存分配失败，训练和评估会按当前类别重试 CPU（`runtime.mps_fallback_to_cpu: true`）。也可通过 `--device cpu` 显式使用 CPU。不要在同一进程里并行启动多个全量类别任务。
- 在 24 GB 机器上首次完整处理 VisA 仍需考虑归档、解压数据、预训练权重、操作系统及其他应用占用；避免同时运行多个训练/评估进程。

## 测试

```bash
pytest -q
```

测试覆盖 VisA 图像/掩码加载和官方多值掩码的二值化转换。完整基准训练和测试需先下载数据；建议先运行 `--category candle` 做端到端检查。

## 许可与第三方依赖

### 项目代码

本仓库原创代码以根目录 [LICENSE](LICENSE) 中的 MIT License 发布。MIT 许可仅适用于本仓库代码和文档，不扩展到数据集、预训练权重或依赖项。

### VisA 数据集与划分

- VisA 图像和标注由 Amazon 官方发布，数据许可为 **Creative Commons Attribution 4.0 International (CC BY 4.0)**。请阅读 [CC BY 4.0 正文](https://creativecommons.org/licenses/by/4.0/) 并遵守署名、标注修改及其他适用要求；本项目不重新分发数据集。
- 官方来源、下载地址、数据说明及引用信息见 [Amazon Science spot-diff](https://github.com/amazon-science/spot-diff) 和 [官方 S3 归档](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)。项目使用该仓库发布的 `split_csv/1cls.csv` 划分；其代码仓库采用 Apache-2.0，参见其 [LICENSE](https://github.com/amazon-science/spot-diff/blob/main/LICENSE)。
- 若使用 VisA 结果，请引用：Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang, Onkar Dabeer, “SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation,” ECCV 2022 / arXiv:2207.14315。

### 模型与依赖许可清单

本项目实际调用 `open-edge-platform/anomalib` 的 `anomalib.models.Patchcore`（底层 `PatchcoreModel`），没有自行实现特征抽取或异常距离推理。Anomalib 按 **Apache License 2.0** 发布，见 [Anomalib LICENSE](https://github.com/open-edge-platform/anomalib/blob/main/LICENSE)。配置使用 torchvision 的 ResNet-18 ImageNet 权重；torchvision 项目许可为 BSD-3-Clause。预训练权重所涉及的 ImageNet 数据/使用条件应与代码许可分开确认。

下表记录 Anomalib PatchCore 模型栈和项目直接使用的主要依赖许可证。Anomalib 2.9.1 声明需要 Lightning、timm、TorchMetrics 等运行依赖；其余传递依赖和打包许可证文件请以所安装版本的元数据为准：

| 依赖 | 用途 | 许可证摘要 |
|---|---|---|
| PyTorch (`torch`) | 张量、MPS/CPU 运算 | Apache-2.0 与发行包中第三方组件许可证（包含 BSD、MIT 等） |
| torchvision | ResNet-18 与图像操作 | BSD-3-Clause |
| anomalib | 官方 Patchcore / PatchcoreModel | Apache-2.0 |
| Lightning | Anomalib 训练/模型基类 | Apache-2.0 |
| timm | Anomalib CNN 特征提取器 | Apache-2.0 |
| TorchMetrics | Anomalib 评估组件 | Apache-2.0 |
| NumPy | 数组与掩码操作 | BSD-3-Clause 及发行包列出的其他许可证 |
| Pillow | 图像读写 | MIT-CMU |
| PyYAML | YAML 配置 | MIT |
| scikit-learn | 指标与混淆矩阵 | BSD-3-Clause |
| Matplotlib | 混淆矩阵和热力图绘图 | Matplotlib License (PSF-based) |
| tqdm | 进度显示 | MPL-2.0 / MIT |
| pytest | 测试 | MIT |

部署或再分发时，建议使用锁定后的依赖版本并生成 SBOM/许可证清单，逐项核对传递依赖和预训练权重来源。此表是项目级摘要，不构成法律意见。
