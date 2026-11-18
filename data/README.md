# 数据格式

仓库不包含训练数据，目前没有配置公开数据下载地址。默认数据根目录为 `data/dataset/`，可通过 `SAGE_CD_DATA_ROOT` 或实验配置中的 `data.root` 指定其他位置。

## 准备后的数据集

训练与数据集评价使用以下结构。具体栅格相对路径由 `manifest.json` 登记：

```text
dataset/
├── manifest.json
├── event_summary.json
├── DATASET_HASHES.json
├── splits/joint/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
├── data/before/
├── data/after/
├── data/susceptibility/
├── label/
└── masks/valid/
```

- `before`、`after`：各六波段 UInt8 GeoTIFF，波段顺序与描述为 B2/B3/B4/B8/B11/B12。
- `susceptibility`：单波段 Float32，保留完整场景相对0–1尺度；不是校准的发生概率。
- `label`：单波段 UInt8，背景0、滑坡1。
- `valid`：单波段 UInt8，0/1共同观测域；有效域外标签在加载时转为忽略值−100。
- 同一样本的所有角色必须具有一致尺寸、CRS 和空间变换。Byte 0/255 均可能是有效光学观测，不能据此推断缺失。

`manifest.json` 记录样本ID、事件、原场景行列偏移及各角色路径；`event_summary.json` 记录事件网格；`DATASET_HASHES.json` 提供核心文件的字节数与 SHA256。加载与权重兼容性检查会验证实际内容，不只检查文件名。

论文实验使用六事件、1294个256×256图块，`splits/joint` 为 train903 / val193 / test198。配置 `data.split_dir` 为 `null` 时读取该目录；更换路径不应改变划分成员或输入语义。光学归一化、先验控制与评价方式见[训练协议](../docs/protocol.md)。

该划分在事件内部随机分配高重叠图块，跨集合共享空间像元；图块还经过标签比例筛选。其指标不能直接代表独立地理泛化或自然背景下的整景误报率。

## 新影像推理

`predict.py` 的新栅格模式直接读取对齐的 `before`、`after`、`valid` 和 `susceptibility` GeoTIFF，不要求上述 manifest、划分列表或标签。输入约束和命令示例见[主说明](../README.md#地理预测)。
