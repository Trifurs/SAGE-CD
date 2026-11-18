# SAGE-CD

**Susceptibility-Adaptive Graph Energy Network for Landslide Change Detection**  
易发性自适应图能量滑坡变化检测网络

面向双时相 Sentinel-2 多光谱影像与相对易发性先验的二值滑坡变化检测。主模型包含 **JDR**（联合差分表征）、**OAGI**（光学亲和图推理）和 **LRBP**（局部易发性基势）三个核心模块，共 **5,012,608** 个参数。

仓库提供主模型、三个结构删除消融、11个文献对比架构，以及统一的训练、评价和 GeoTIFF 推理流程。

## 安装

使用 Python 3.10。如需隔离环境，可在仓库根目录创建虚拟环境，并在终端或IDE中启用它：

```bash
python -m venv .venv
```

启用环境后安装依赖：

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` 固定主要依赖版本。GPU 用户需安装与设备及驱动兼容的 PyTorch 构建；主模型也支持 CPU。运行全部文献对比还需可选依赖：

```bash
python -m pip install -r requirements-comparison.txt
```

DMLCDNet、CDMamba 另需 CUDA 与匹配 PyTorch/CUDA 工具链的真实 `mamba-ssm==2.3.1` selective-scan 扩展。详见[环境配置](docs/environment.md)；各文献架构的输入适配、训练差异与许可证见[对比方法说明](compare/METHOD_REFERENCES.md)。

主模型的单次训练、评价或预测可加 `--device cpu`；完整文献对比需要满足上述 CUDA 条件。

## 数据与权重

**训练数据和模型权重不随 Git 仓库分发，目前没有配置公开下载地址。** 训练前需准备符合[数据格式](data/README.md)的数据；评价和预测需提供本工程训练得到的兼容 checkpoint。

| 内容 | 默认位置 | 环境变量 |
|---|---|---|
| 准备后的数据集 | `data/dataset/` | `SAGE_CD_DATA_ROOT` |
| 训练、评价与预测输出 | `outputs/` | `SAGE_CD_OUTPUT_ROOT` |
| 默认推理权重 | `weights/seed42.pt` | `SAGE_CD_CHECKPOINT` |
| 历史权重可信清单 | `weights/manifest.json` | `SAGE_CD_TRUST_MANIFEST` |

可设置表中环境变量，或创建不会提交到Git的 `local/runtime_paths.json`。以下为相对路径示例：

```json
{
  "data_root": "data/dataset",
  "output_root": "outputs",
  "checkpoint": "weights/seed42.pt",
  "trust_manifest": "weights/manifest.json"
}
```

该文件只配置路径；环境变量优先于其中的值，规则见 [utils/paths.py](utils/paths.py)。也可在实验 JSON 中显式配置 `data.root`、`data.split_dir`、`output_root` 和 `output_dir`，并使用 `--config`；显式配置的自定义路径优先。相对路径以仓库根目录解析。更换数据位置不会跳过内容哈希、划分成员或输入协议检查。

本工程训练所得 native checkpoint 可直接读取。兼容历史 v5 checkpoint 时，需要另行取得可信来源的 `weights/manifest.json` 及与其 SHA256 完全匹配的权重；也可用 `SAGE_CD_TRUST_MANIFEST` 指定可信清单位置。不要为来源不明的权重自行生成可信清单。未知文件不会回退到不受限的 pickle 读取。

## 训练与评价

默认配置为 [configs/default.json](configs/default.json)。首次训练前配置好数据位置；以下单次训练示例显式指定输出目录，后续命令均使用同一目录：

```bash
python train.py --config configs/default.json --output-dir outputs/runs/sage_cd/seed42
```

使用训练输出中的验证最优权重，分别评价验证集或测试集：

```bash
python evaluate.py --checkpoint outputs/runs/sage_cd/seed42/best.pt --split val
python test.py --checkpoint outputs/runs/sage_cd/seed42/best.pt
```

默认从 checkpoint 读取模型、种子和输入协议。若其中记录的数据目录已不存在，会尝试配置的默认数据位置；要强制使用另一目录，请提供兼容的 `--config`。显式配置须保留对应权重的种子、归一化及先验曝光设置。训练只根据验证集选择权重，评价阈值固定为0.5。

继续训练使用同一次运行的完整 checkpoint 和保存的配置：

```bash
python train.py --config outputs/runs/sage_cd/seed42/config.json --resume outputs/runs/sage_cd/seed42/last.pt --epochs 400
```

恢复会校验源码、数据、训练配方、执行精度、优化器和随机数状态。历史 v5 权重仅支持推理，不能直接恢复其训练状态。

## 批量实验

批量入口使用种子42、123、2026、3407、777，各条件共享[训练与评价协议](docs/protocol.md)。

| 分组 | 训练数 | 内容 |
|---|---:|---|
| `main` | 5 | 完整 SAGE-CD |
| `comparison` | 55 | 11个文献架构 |
| `ablation` | 15 | 分别删除 JDR、OAGI、LRBP |
| `prior` | 20 | SAGE-CD neutral/shuffled；CDMamba、SMOW-Net neutral |
| `all` | 95 | 以上全部 |

```bash
python run_experiments.py all --dry-run
python run_experiments.py all --background
python run_experiments.py --follow
python run_experiments.py --status
```

批量结果位于输出根目录的 `suites/<suite>/runs/<实验键>/`，与上面的单次训练目录分开。默认训练后评价验证集；加 `--evaluate-test` 才会评价已选定权重的测试集。`--follow` 显示总进度、当前运行、epoch 和 batch；Ctrl+C 只结束查看。恢复已有套件时，将程序打印的 suite 目录传给 `--resume`：

```bash
python run_experiments.py --resume outputs/suites/your-suite --background
```

## 地理预测

对准备后的数据导出 patch 概率、二值 GeoTIFF 和事件拼接图：

```bash
python predict.py --checkpoint weights/seed42.pt --split test --output outputs/predictions/test
```

对新的、未标注的对齐栅格进行整景预测：

```bash
python predict.py --checkpoint weights/seed42.pt --before inputs/before.tif --after inputs/after.tif --valid inputs/valid.tif --susceptibility inputs/susceptibility.tif --output outputs/predictions/scene
```

前后影像各含六个 UInt8 波段，顺序为 B2/B3/B4/B8/B11/B12；`valid` 为显式0/1共同观测掩膜，易发性为 Float32 相对指数。新栅格模式不需要标签或准备数据集目录。整景采用重叠概率平均，不覆盖已有非空输出目录。详细输入、归一化及 NoData 约定见[协议](docs/protocol.md)。

完整主模型可选 `--fast-inference`，默认关闭。该路径使用相同权重，仅用于推理；FP32 计算顺序会产生微小舍入差异，不提供单独的先验差分诊断。

## 结果与适用范围

在固定随机重叠切块划分下，SAGE-CD 五种子测试 unique-pixel IoU 为 **77.568±0.784%**，高于所评估11个文献架构 observed 条件的平均值；相对独立重训 neutral 的平均增益为 **1.015 pp**。三个结构删除对照的平均 IoU 均较低。

这些结果不表示逐种子、逐事件或统计显著领先。当前 observed 未优于保留分布的 shuffled 输入；随机重叠切块存在跨集合空间依赖，不能据此宣称独立地理泛化。完整12模型结果、先验对照、消融和限制见[结果说明](docs/results.md)。

## 项目结构与检查

```text
models/       主模型、结构删除和可选快速推理
compare/      11个文献架构的适配与参考文献
third_party/  必要上游源码、出处和许可证
datasets/     输入加载、先验控制与数据完整性检查
losses/       masked BCE
metrics/      唯一像元、事件及易发性分层指标
configs/      主模型、对比、消融与先验控制配置
utils/        配置、训练、权重和栅格推理工具
docs/         协议、结果及科学指标源表
tests/        单元与恢复测试
```

安装开发依赖后运行检查：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

需要 CUDA 或额外后端的检查取决于相应依赖是否可用。第三方代码各自保留原有使用条款，详见 [third_party/README.md](third_party/README.md)。
