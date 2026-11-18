# 训练与评价协议

主模型、文献架构、结构删除和先验控制使用以下共同配方。文献架构的专属预训练与原论文训练策略不属于本比较协议。

| 项目 | 设置 |
|---|---|
| 数据 | 事件内随机重叠切块，`splits/joint`；train903 / val193 / test198 |
| 种子 | 42 / 123 / 2026 / 3407 / 777，全部报告 |
| 输入 | 前后各6个光学波段和1个P槽；neutral仍为13槽且不传递真实P |
| 光学 | 每patch、每波段、每日期在有效域内min–max；常量有效波段置0.5 |
| 先验 | 保持原相对尺度；neutral固定训练均值0.27659374797433367；无效域置0 |
| 训练替换 | 每训练样本以0.25概率将模型输入P替换为neutral；val/test不随机替换 |
| 损失 | masked BCE；`bce_weight=1`、`pos_weight=1`；label=−100或valid=false不计 |
| batch / workers | 8 / 8；pin memory、prefetch2、persistent_workers=false |
| 预算 / 早停 | 400轮上限；min_epochs50；patience20；min_delta1e−4 |
| 优化器 | CUDA fused AdamW；lr1e−4、wd1e−4；bias和ndim≤1参数无衰减；gradclip1 |
| 调度 | 5轮线性warmup；val IoU Plateau max；factor0.5、patience8、cooldown1、绝对threshold1e−4、min_lr1e−6 |
| 训练数值 | BF16 autocast；参数/optimizer为FP32；无GradScaler |
| 验证 / 测试 | FP32前向、允许TF32；matmul high；cuDNN benchmark=false |
| 最优权重 | val unique-pixel IoU严格最大值；与早停的min_delta改善分开记录 |
| 阈值 | sigmoid概率≥0.5，固定不搜索 |
| 重叠 | 同事件相同地理像元先平均概率，再阈值；每地理像元评分一次 |

## 模型与控制条件

SAGE-CD包含JDR（联合差分表征）、OAGI（光学亲和图推理）、LRBP（局部易发性基势）。四步有限图更新不是精确能量求解；P不是校准的发生概率。

三个结构删除均独立训练，不能将各删除差值相加作为模块归因：

| 条件 | 删除范围 | 分配参数量 |
|---|---|---:|
| 完整SAGE-CD | — | 5,012,608 |
| deleteJDR | 删除局部common-regression支路，保留普通时相骨干 | 4,795,660 |
| deleteOAGI | 关闭图及依赖图的precision/edge路径，保留LRBP unary | 5,011,719 |
| deleteLRBP | 删除LRBP模块 | 5,008,911 |

删除OAGI时，为配对初始化保留1320个结构上不活跃的分配参数。删除条件并非容量完全匹配、相互独立的功能开关。

neutral和shuffled也是独立重训条件。neutral在共同valid域内使用固定训练均值；shuffled只在每个patch的共同valid域内进行确定性保值双射，保留P值分布、改变空间位置。两者与同一权重的推理期输入干预不同。架构输入重排及共同损失适配详见[对比方法说明](../compare/METHOD_REFERENCES.md)。

## 统计支持与限制

评价域为所选split图块的唯一有效像元并集，不是完整场景普查。每个种子先计算指标，再报告五种子算术均值和样本SD；种子是优化重复，不是独立事件重复。前景IoU、前景/背景两类mIoU和六事件等权macro IoU分别报告。

易发性分层在预测后读取原始observed P，对所有曝光条件使用相同箱边：0、0.05、0.1、0.2、0.4、0.6、0.8、1，末箱包含1；low-P定义为P<0.1。空前景patch的FP/FPR使用patch观测口径，重叠部分重复计数，不等于地理唯一像元或自然整景误报率。

数据完整性检查验证实际文件哈希及划分成员。原图块经过标签比例筛选，且随机划分存在跨split空间重叠；同split内去重不能消除跨split依赖。当前分数不能支持独立地理泛化，也不能直接代表自然背景下的整景误报表现。

## 新栅格推理

输入为同网格、同CRS的双时相六波段UInt8影像、Float32相对P和UInt8 0/1 valid。六波段顺序为B2/B3/B4/B8/B11/B12，光学按上述patch内规则归一化。训练patch为256×256，推理最大滑窗stride96；首尾锚定覆盖边界，小于256的影像复制上下文。

概率GeoTIFF的NoData为−9999，二值GeoTIFF的NoData为255。observed部署必须提供P；只有已按neutral曝光训练的条件可不消费真实P，不能仅更换输入就声称完成独立重训neutral对照。
