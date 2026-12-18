# industrial-anomaly-demo

面向工业外观异常检测的可复现实验项目：使用 Amazon 官方 VisA 数据集和 [Anomalib](https://github.com/open-edge-platform/anomalib) 提供的 `anomalib.models.Patchcore` 模型，实现正常样本 Memory Bank 建库、图像级检测、像素级异常定位、混淆矩阵与热力图导出。项目提供面向 Apple Silicon 的 MPS 优先策略，并保留 CPU 回退。

> 这是研究/演示基线，不是经安全认证或生产验收的质检系统。部署前请在目标相机、光照、工艺和误检成本下独立验证阈值及性能。

## 功能

- 使用 VisA 官方 `1cls.csv` 划分：训练只读取正常样本；再从官方 test 按类别标签分层抽取一部分为 validation，剩余样本作为本项目最终 test。
- 直接使用 Anomalib 的 `Patchcore` / `PatchcoreModel` 执行特征提取、patch embedding、最近邻异常分数和 anomaly map 生成。
- 训练期逐批收集 Anomalib 的正常 patch embeddings；支持有界随机 reservoir 和 Anomalib `KCenterGreedy` 两种 Memory Bank 采样策略。
- 提供自动实验流水线（`scripts/auto_train.py`）：特征缓存 → 分阶段参数搜索 → 阈值校准 → 约束门控排序 → 导出可复现 best 产物。
- 使用带标签 validation split 选择图像/像素阈值与超参，最终 test 不参与选择；auto 路径用 `scripts/evaluate.py` 对 held-out test 只评一次。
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
├── val/good|bad/               # 从官方 test 按类别分层抽出的验证子集
├── test/good|bad/              # 剩余 held-out 测试子集
└── ground_truth/{val,test}/bad/ # 对应二值缺陷掩码
```

默认 `VALIDATION_FRACTION=0.2`，按 category 和 normal/anomaly 分层抽取；`SEED=42` 保证重复准备得到相同划分。由于从官方 test 留出 validation，项目剩余 test 子集不再等同于原始完整官方 benchmark。严谨报告标准 VisA 指标时，应另行保留完整官方 test，或使用独立采集的 validation 数据。下载和解包位置默认位于 `datasets/visa/`，下载归档与生成数据均被 Git 忽略。脚本会检查文件存在：已有归档/CSV 会跳过对应下载；若要强制重新下载，设置 `FORCE_DOWNLOAD=1`。可以通过环境变量 `DATA_DIR` 更改位置；`PYTHON` 可指定 Python 可执行文件。单类别转换也可以单独运行：

```bash
python scripts/prepare_visa.py \
  --source-root datasets/visa/raw/VisA \
  --split-file datasets/visa/split_csv/1cls.csv \
  --output-root datasets/visa/1cls \
  --categories candle \
  --validation-fraction 0.2 --seed 42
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

支持 `--data`、`--device auto|mps|cpu|cuda`、`--batch-size`、`--workers`、`--img-size`、`--memory-bank-size`、`--coreset-strategy random|kcenter`、`--coreset-candidate-size`、`--seed` 和 `--config`。这些选项会覆盖 YAML 中对应设置，配置文件仍可作为可复现运行的默认记录。CPU 是 CPU 后端，并非 MPS：Apple Silicon 上 `auto` 通常选择 MPS；`--device cpu` 会强制使用 CPU。`--workers 0` 表示 DataLoader 在主进程加载数据，是 macOS 的稳定默认值，并不表示模型用 CPU 计算。

PatchCore 是无梯度的正常特征建库算法，没有反向传播或优化器 epoch 循环；训练只遍历训练集一遍，因此 `training.epochs` 固定为 `1`。CLI 接受 `--epochs 1` 以便明确流程，设置其他值会给出错误。每个类别独立建库，模型、validation 选出的阈值和验证统计写入 `outputs/checkpoints/<category>/patchcore.pt` 及 `training.json`。默认模型为 Anomalib 常用 `wide_resnet50_2` + `layer2/layer3`，`num_neighbors=9`。首次使用 `pretrained: true` 时，timm/torchvision 会按所选 backbone 下载 ImageNet 权重；需网络可达或预先缓存权重。无网络时可将配置的 `model.pretrained` 设为 `false`，但这会改变特征质量和结果。

训练使用所有官方 train 正常图片建立 Memory Bank，不再从训练集拿正常图校准。图像阈值默认按 validation 上 `image_target_recall=0.95` 选取：在满足目标召回率的阈值中选较高者，以减少误报；像素阈值默认最大化 validation F1。可分别把 `image_threshold_strategy` / `pixel_threshold_strategy` 设为 `f1` 或 `target_recall`。阈值选择统计会保存到训练 metadata 中。validation 参与阈值和超参数选择，不得再作为最终结果报告；最终指标只在留出的 test 子集计算。

## 自动搜索流水线（auto_train）

单次 `trainer` 适合固定超参复现；需要在 Memory Bank、近邻数、backbone/层/分辨率上做约束感知选型时，使用自动流水线。配置见 [configs/auto_search.yaml](configs/auto_search.yaml)，**不替代** `configs/default.yaml`。

```bash
# 预览分轮试验数（不跑模型）
python scripts/auto_train.py --config configs/auto_search.yaml --category candle --dry-run

# 分阶段搜索（推荐）：R1→R4 串联，最终一轮写出 best
python scripts/auto_train.py --config configs/auto_search.yaml --category candle --round all

# 只跑某一轮（需已有上一轮 report_roundN.json）
python scripts/auto_train.py --config configs/auto_search.yaml --category candle --round 4

# 无 search.rounds 时，或显式 --round grid：跑完整笛卡尔积后备网格
python scripts/auto_train.py --config configs/auto_search.yaml --category candle --round grid
```

支持 `--config`、`--category`（逗号分隔）、`--device`、`--data`、`--dry-run`、`--round 1|2|3|4|all|grid`。

### 流水线做了什么

1. **Backbone 权重预热**：对本轮唯一 `(backbone, layers, pretrained)` 各实例化一次，把 ImageNet 权重暖到 timm/HF hub 本地缓存；缺网或缺权重时尽早失败。
2. **特征缓存（patch embeddings）**：按 `(category, backbone, image_size, layers, pretrained, split)` 落盘到 `outputs/feature_cache/`；同一特征组只抽一次 train 特征。这与权重缓存是两回事：权重在 hub 缓存，embeddings 在项目 `feature_cache`。
3. **Memory Bank**：从缓存特征流式建库（`random` reservoir 或 `kcenter`）。银行大小优先用绝对 `memory_bank_size`（跨 256/384 可预期）。KCenter 候选池会自动扩到 `max(configured, 4 × capacity)`，避免「要了 50k 实际只得到 25k」的静默截断。
4. **Validation 打分缓存**：每个 `(bank, num_neighbors)` 组合的 val 分数缓存到 `artifacts/.../scores/`，改阈值策略可离线重算。
5. **阈值**：图像默认 `maximize_recall_under_fpr_constraint`（`target_recall` + `max_fpr` 来自 objective/constraints）；像素默认 `f1`。达不到约束的组合标记 `feasible=false`。
6. **约束门控排序**：硬过滤 `max_fpr`、`min_pixel_auroc`、延迟、bank 体积；在可行集上按 `primary_metric`（默认 `image_auroc`）排序，并依次偏好更低 image FPR、更高本侧 AUROC/precision、更高另一侧 AUROC。中间轮若全不可行，会用「当前最优但不可行」的 trial 作为下一轮种子；**最终轮**若仍无可行解则报错退出，不会静默交差。

### 分阶段搜索（默认 `search.rounds`）

| 轮次 | 名称 | 扫什么 | 说明 |
|---|---|---|---|
| R1 | bank | `coreset_sampling` × `memory_bank_size` | 默认特征上选建库策略 |
| R2 | operating_point | `num_neighbors` | 固定 R1 赢家的 bank |
| R3 | features | `backbone` × `layers` × `image_size` | 打破 AUROC 上限；每组特征只抽一次 |
| R4 | refine | `memory_bank_size` × `num_neighbors` | 在 R3 赢家特征上重调 bank/k（R1/R2 是在弱特征上定的） |

业务目标与门控写在配置的 `objective` / `constraints`（例如 image recall≥0.99、pixel AUROC≥0.95、`max_fpr`、延迟与 bank MB 上限）。`max_fpr` 受 val 正常样本量离散影响（VisA candle 约 20 张正常 val 时步进 0.05）；过紧会导致「无可行模型」。

### 产物布局

```text
artifacts/auto/<experiment>/<category>/
├── report_round1.json … report_round4.json   # 每轮试验、可行/拒绝原因、赢家
├── banks/*.pt                               # Memory Bank 工件
├── scores/<scoring_key>/                    # val 分数与延迟缓存
├── trials/*.json
└── best/
    ├── patchcore.pt                         # memory_bank + metadata
    ├── config.yaml                          # 当时完整 auto 配置快照
    ├── trial.json                           # 赢家 validation 指标与阈值
    └── test_metrics.json                    # 由 evaluate.py 写出（见下）
```

特征缓存默认在 `outputs/feature_cache/<category>/`（与 `outputs` 根目录配置一致）。

### Held-out 测试（只评一次）

```bash
python scripts/evaluate.py --model artifacts/auto/visa-patchcore-auto/candle/best
# 需覆盖已有 test 报告时才加 --force
python scripts/evaluate.py --model artifacts/auto/visa-patchcore-auto/candle/best --force
```

test 不参与搜索与阈值；重复评估默认拒绝，避免「刷」held-out 数字。小 validation 上贴着 FPR 边界选出的阈值，在 test 上常见召回/FPR 落差；继续拧同一搜索空间里的 bank/k 往往收益有限，更有效的是更大/独立的 validation 或换模型族。

## 测试与可视化

### 单次训练路径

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

### Auto 路径

见上一节 `scripts/evaluate.py`；指标写入 `artifacts/auto/.../best/test_metrics.json`，并可选导出混淆矩阵与热力图。

`metrics.json` / `test_metrics.json` 分别记录图像级和像素级 ROC-AUC、Average Precision、Precision、Recall、F1、所用阈值及 `[TN, FP; FN, TP]` 混淆矩阵。像素级指标默认在 `128 × 128` 网格上计算，以减小内存需求；模型热力图仍按输入图像尺寸输出。`evaluation.max_visualizations` 控制每类最多导出的可视化数，`pixel_metric_size` 可调整像素指标分辨率。

> 阈值只用 validation 的标签选择，不使用最终 test 标签调阈值。由于 validation 是从官方 test 派生，剩余 test 仅是本项目的 held-out 子集，不应宣称为完整官方 split 指标。不同类别之间的分数尺度不应直接比较。

## M5 Pro / 24 GB 内存建议

- 默认 `device: auto` 会优先选择可用的 MPS；`num_workers: 0`、`batch_size: 4` 和 `image_size: 256` 是稳妥起点。
- 默认 Memory Bank 上限为 10,000 个 patch；特征逐 batch 流过 Anomalib 模型，Memory Bank 位于所选计算设备。若系统内存紧张，可减少 `memory_bank_size`、`batch_size` 或 `image_size`。
- Anomalib PatchCore 对最近邻搜索分块，计算发生在所选 `device` 上。MPS 使用统一内存，因此应从小 batch 开始。层 `layer2`/`layer3` 的 patch 数随图像分辨率增长，256×256 是默认质量/资源折中。
- 默认 `coreset_strategy=kcenter`：先对全部 patch 做有界随机候选抽样，再调用 Anomalib `KCenterGreedy` 选候选池约 1/4 作为 bank。单次 trainer 默认 `coreset-candidate-size=40000`；auto 路径会对候选池做 `max(configured, 4 × memory_bank_size)` 扩容，保证绝对 bank 大小可达。KCenter 不是对全部 patches 的精确全局 coreset。与随机 reservoir 对比时请固定 bank 大小和 validation split。
- auto 流水线在 M5 Pro 上建议 `batch_size: 8`（OOM 再降到 4）、`num_workers: 0`；R3 会按特征组多次抽特征，R4 的大 bank kcenter 可能较慢，属预期。特征与 score 缓存可跨轮复用，中断后可从 `--round N` 续跑。
- 若 MPS 算子或内存分配失败，训练和评估会按当前类别重试 CPU（`runtime.mps_fallback_to_cpu: true`）。也可通过 `--device cpu` 显式使用 CPU。不要在同一进程里并行启动多个全量类别任务。
- 在 24 GB 机器上首次完整处理 VisA 仍需考虑归档、解压数据、预训练权重、操作系统及其他应用占用；避免同时运行多个训练/评估进程。

## 单元测试

```bash
pytest -q
```

测试覆盖 VisA 加载、feature cache、Memory Bank 采样、分轮搜索、阈值策略、约束排序与 auto_train 回退行为等。完整基准训练和测试需先下载数据；建议先对 `candle` 跑 `--round all` 再 `scripts/evaluate.py` 做端到端检查。

## 许可与第三方依赖

### 项目代码

本仓库原创代码以根目录 [LICENSE](LICENSE) 中的 MIT License 发布。MIT 许可仅适用于本仓库代码和文档，不扩展到数据集、预训练权重或依赖项。

### VisA 数据集与划分

- VisA 图像和标注由 Amazon 官方发布，数据许可为 **Creative Commons Attribution 4.0 International (CC BY 4.0)**。请阅读 [CC BY 4.0 正文](https://creativecommons.org/licenses/by/4.0/) 并遵守署名、标注修改及其他适用要求；本项目不重新分发数据集。
- 官方来源、下载地址、数据说明及引用信息见 [Amazon Science spot-diff](https://github.com/amazon-science/spot-diff) 和 [官方 S3 归档](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)。项目使用该仓库发布的 `split_csv/1cls.csv` 划分；其代码仓库采用 Apache-2.0，参见其 [LICENSE](https://github.com/amazon-science/spot-diff/blob/main/LICENSE)。
- 若使用 VisA 结果，请引用：Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang, Onkar Dabeer, “SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation,” ECCV 2022 / arXiv:2207.14315。

### 模型与依赖许可清单

本项目实际调用 `open-edge-platform/anomalib` 的 `anomalib.models.Patchcore`（底层 `PatchcoreModel`），没有自行实现特征抽取或异常距离推理。Anomalib 按 **Apache License 2.0** 发布，见 [Anomalib LICENSE](https://github.com/open-edge-platform/anomalib/blob/main/LICENSE)。默认 backbone 为 `wide_resnet50_2`，预训练权重由 timm/torchvision 下载；各项目许可及预训练权重涉及的 ImageNet 数据/使用条件应与本仓库代码许可分开确认。

下表记录 Anomalib PatchCore 模型栈和项目直接使用的主要依赖许可证。Anomalib 2.9.1 声明需要 Lightning、timm、TorchMetrics 等运行依赖；其余传递依赖和打包许可证文件请以所安装版本的元数据为准：

| 依赖 | 用途 | 许可证摘要 |
|---|---|---|
| PyTorch (`torch`) | 张量、MPS/CPU 运算 | Apache-2.0 与发行包中第三方组件许可证（包含 BSD、MIT 等） |
| torchvision | Anomalib backbone / 图像操作 | BSD-3-Clause |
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
