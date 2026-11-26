# DSGLE 使用说明

[English README](README.md) · [模块结构与兼容说明](docs/architecture.md)

本目录是可独立运行的 DSGLE 项目。输入为 **13 通道有云光学影像 + 2 通道 SAR 影像**，输出为 **13 通道去云光学影像**。默认模型参数量为 **231,334，约 0.23 M**。

## 代码放在哪里

| 位置 | 功能 |
|---|---|
| `train.py` / `test.py` | 训练、测试命令行入口 |
| `configs/` | 数据路径、超参数和输出目录 |
| `dsgle/models/` | 融合模块、条件演化器、Mamba、速度演化器、解码器及完整模型 |
| `dsgle/data/` | 数据集、文件配对、数据划分和归一化 |
| `dsgle/engine/` | 训练循环、推理恢复和测试评估 |
| `dsgle/losses.py` / `metrics.py` | 损失函数与六项评价指标 |
| `dsgle/utils/` | 检查点发现和权重加载 |
| `tests/` | 数据、模型、配置及完整小图流程的回归测试 |

## 环境

已验证环境为 Python 3.10、PyTorch 2.1.1+cu118、Mamba 1.1.3、causal-conv1d 1.1.1。依赖版本见 `requirements.txt`；安装步骤见英文 README。完整模型需要 CUDA 和对应的原生 Mamba 扩展。

已有可运行原代码的环境时，在本目录执行：

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

## 训练和测试

在本目录打开终端。路径含空格时加双引号。

```powershell
python train.py --config configs/train.json --data-root "D:\datasets\Data_LuojiaSET-OSFCR"
python test.py --config configs/test.json --data-root "D:\datasets\Data_LuojiaSET-OSFCR\test" --checkpoint "checkpoints/train/mamba_rf_best.pth"
```

也可以直接修改 JSON 配置；命令行参数优先于 JSON。所有相对路径均相对于**运行命令时的工作目录**。建议把本机配置另存为 `configs/train.local.json` 和 `configs/test.local.json`，这类文件已被 Git 忽略。

训练默认参数沿用原主程序：500 个 epoch、batch size 为 1、学习率为 `5e-5`、潜态维度为 39、`evolve_steps=3`、关闭 AMP、损失权重为 `0.8/0.2`。三个时间点对应两次演化更新，参数在各步共享。

默认从输出目录下的 `mamba_rf_latest.pth` 续训；重新训练使用 `--no-resume`。测试的 `--checkpoint` 可以指定文件或目录，指定目录时优先选择 best，其次选择 latest。旧版 `velocity_predictor.` 权重命名仍可转换加载。测试默认严格检查权重，确需部分加载时使用 `--allow-partial-checkpoint`。

查看全部选项：

```bash
python train.py --help
python test.py --help
```

## 数据和结果

训练/验证支持 `train/{cloud,S1,S2}`、`val/{cloud,S1,S2}` 目录，以及可选的 `train_set.txt`、`val_set.txt` 文件清单；也保留五个云量区间的目录组织方式。测试使用 `test/云量区间/{cloud,S1,S2}`，具体命名及配对示例见英文 README。

光学影像范围为 `[0, 10000]`，SAR 范围为 `[-25, 0]` dB，输入模型前统一归一化到 `[-1, 1]`。每组影像应为同样空间尺寸，完整模型使用正方形、偶数边长的影像。

默认训练输出到 `checkpoints/train/`，仅保存 `.pth` 检查点、`training_log.txt` 和实际使用的 `config.json`，不保存影像。测试只计算六项评价指标，在终端打印逐图结果，并汇总各云量分组及整体结果；`outputs/test/` 下仅写入汇总指标文件 `test_results.txt`，不保存影像或创建各分组输出目录。整体指标按样本平均，样本较多的分组贡献相应更大。RMSE、MAE、PSNR、SSIM 使用 `[0, 1]` 光学值，SAM 单位为弧度，指标定义沿用原实现。数据、权重、输出、缓存和本机配置已加入 `.gitignore`。

## 验证

```bash
python -m unittest discover -s tests -v
```

测试使用临时合成 GeoTIFF 输入，不使用正式数据集或已有训练权重，覆盖数据读取、配对、归一化、配置、检查点及模型组件。CUDA 测试覆盖原生 Mamba 演化、小图训练续训和仅计算指标的分组测试，原生 CUDA 后端不可用时跳过。此次整理已核对 163 个权重键及形状；原模型与拆分后模型在同一输入上的 CUDA 推理输出差值为 0。具体检查范围见 `docs/architecture.md`。
