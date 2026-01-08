# 基于 CNN–LSTM 的智能音乐教学系统（可复现代码包）

本仓库整理了论文 智能音乐教学系统基于卷积神经网络与长短期记忆网络混合模型 的自定义代码与复现实验脚本，包含数据预处理、训练、评估、最小测试集与运行说明，便于读者复现实验流程。

## 仓库内容
- `src/` 采用 TensorFlow（Keras）实现的 CNN–LSTM 混合模型与训练工具
- `scripts/` 数据准备、预处理、训练、评估的一键脚本
- `configs/` 复现实验的 YAML 配置
- `tests/` 合成的极小测试数据与冒烟测试，用于快速验证流水线可运行
- `docs/` 环境与复现细节说明

## 环境依赖
- 操作系统：Linux/macOS（在 Ubuntu 20.04 做过验证）
- Python：3.10+
- GPU 可选，完整训练建议使用支持 CUDA 的显卡

### 安装
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

## 数据获取与许可说明（公开数据集）
仓库未打包分发 MAESTRO、MedleyDB、MIREX 的原始音频或 MIDI 文件，原因是许可与平台分发限制。
仓库提供了从官方渠道下载与本地构建清单文件的脚本，读者可按许可自行获取数据。

### MAESTRO（MIDI and Audio Edited for Synchronous TRacks and Organization）
- 使用版本：MAESTRO v3.0.0
- 许可：CC BY-NC-SA 4.0
- 官方页面：https://magenta.tensorflow.org/datasets/maestro
下载与准备：
```bash
bash scripts/download_maestro_v3.sh /path/to/data
python scripts/prepare_maestro.py --data_root /path/to/data/maestro-v3.0.0
```

### MedleyDB 2.0 Audio
- DOI：10.5281/zenodo.1715174
MedleyDB 的下载可能需要在 Zenodo 页面同意相关条款，脚本会读取你本地放置的压缩包或解压目录。
```bash
python scripts/prepare_medleydb.py --data_root /path/to/data/medleydb
```

### MIREX（Music Information Retrieval Evaluation eXchange）
MIREX 的部分任务提供公开可下载的 query set，隐藏集合不可下载。本仓库支持把可下载子集作为外部测试集使用。

## 预处理流程
音频统一转换为单声道并重采样到 22,050 Hz，完成静音裁切与响度归一化，再转为 log-mel 特征。
默认参数：
- 短时傅里叶变换（Short-Time Fourier Transform，STFT）窗口 2048，hop 512
- mel bins 128

运行：
```bash
python scripts/preprocess_audio.py --manifest manifests/maestro_train.csv --out_dir features/maestro
```

## 训练
仓库提供了与论文任务一致的多任务设置（分类 + 回归）。
```bash
python scripts/train.py --config configs/paper_default.yaml
```

## 评估
```bash
python scripts/evaluate.py --config configs/paper_default.yaml --checkpoint outputs/run_001/best.ckpt
```

## 一键复现（快速验证）
使用仓库自带的合成小数据集做端到端冒烟测试：
```bash
bash scripts/run_smoke_test.sh
```

## 复现细节
- 训练过程记录随机种子与关键超参数
- 数据划分清单保存于 `splits/`
- 提供 `CITATION.cff`，并附带 Zenodo 归档生成 DOI 的说明

## 许可
代码采用 MIT License（见 `LICENSE`）。

## 引用方式
在 GitHub 创建 release 并通过 Zenodo 归档生成 DOI 后，将 DOI 填入 `CITATION.cff`，引用对应归档版本即可。
