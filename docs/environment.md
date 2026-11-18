# 环境配置

## 基础依赖

参考 Python 版本为3.10。主模型、数据读取、损失和推理需要 `torch`、`numpy`、`rasterio` 与 `tqdm`；固定版本列于 [requirements.txt](../requirements.txt)。在仓库根目录安装：

```bash
python -m pip install -r requirements.txt
```

GPU 运行需选择与设备及驱动兼容的 PyTorch 构建。参考实验使用 PyTorch 2.11.0、CUDA 13.0；CPU 可用于主模型运行与兼容性检查，但不等同于论文的 GPU 训练数值路径。

## 文献对比依赖

```bash
python -m pip install -r requirements-comparison.txt
```

额外依赖包含 `torchvision`、`Pillow`、`einops` 和 `monai==1.3.0`。DMLCDNet 与 CDMamba 必须使用 CUDA，以及与 Python/PyTorch/CUDA 工具链匹配的真实 Mamba selective-scan 扩展：

```bash
python -m pip install mamba-ssm==2.3.1 --no-build-isolation
```

该命令可能需要对应 CUDA 开发工具链；不兼容的预编译扩展需要按上游说明重新构建。这两个模型没有 CPU 近似回退。主模型和其余九个文献架构支持 CPU 前向；单独运行 SAGE-CD 不导入 Mamba 后端。

当前适配不强制依赖 `timm`、`causal-conv1d` 或 `xFormers`。全部对比架构从头训练，不隐式下载预训练权重。具体结构、模态和损失适配边界见[对比方法说明](../compare/METHOD_REFERENCES.md)。

## 执行精度与恢复

共同实验使用 batch8、CUDA BF16 autocast 训练、FP32 参数/优化器，以及 FP32 前向和允许 TF32 的验证/测试。训练时不使用 GradScaler。完整设置见[协议](protocol.md)。

设备、精度、软件后端和输入协议属于执行记录。native checkpoint 保存优化器、调度器和随机数状态，恢复时会核对执行与实验身份；更换后端不保证严格续训等价。历史 v5 checkpoint 需要独立取得的可信 SHA 清单，只支持兼容权重推理。

## 开发检查

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

CUDA 和可选后端检查需要对应运行条件；仅通过 CPU 检查不代表已运行完整 GPU 对比实验。
