# TinyLM (TinyStories)
使用在 TinyStories 上训练的 6 层 Transformer 续写英文故事。

## 模型架构
使用 Decoder-only Transformer，共有 3453504 个可训练参数。上下文窗口为 256 个 token；各组件说明如下：

| 组件 | 配置 |
| --- | --- |
| 输入 | 字节级 BPE 分词，词表大小 4096，每个 token 映射为 192 维向量 |
| 因果自注意力 | 每层 4 个注意力头，每头 48 维，对 query 和 key 应用 RoPE |
| 前馈网络 | 每层先将向量从 192 维扩展到 768 维，经 GELU 激活后投影回 192 维 |
| 输出 | 最后一层后经过 RMSNorm，再投影到词；输出投影与输入嵌入共享权重 |

每个解码器层依次执行因果自注意力和前馈网络。两个子层都先做 RMSNorm，再将计算结果与子层输入相加（残差连接）。

## 安装
在项目根目录用 PowerShell 和 Python 3.12 运行以下命令。这里指定使用 CUDA 12.6 版 PyTorch，仅用 CPU 时跳过。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install "torch==2.13.0+cu126" --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
```

## 训练
首次使用时依次运行以下命令，这会进行：
- `src.prepare` 按需下载 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)，将分词器和数据缓存到 `data/tinystories/`，默认使用 5000 万个训练目标和 65536 个独立验证目标
- `src.train` 将验证损失最低的模型和分词器一起保存到 `model/tinystories.pt`，配置和日志写入 `results/tinystories.*`
    - `--device cuda` 强制使用 GPU，`--device cpu` 强制使用 CPU
    - 支持 `--stop-after 1000` 指令

```powershell
& $py -m src.prepare
& $py -m src.train --device cuda
```

已有 `model/tinystories.resume.pt` 时，可从最近的断点继续训练。

```powershell
& $py -m src.train --resume --device cuda
```

## 生成
将训练结果写入 `model/` 后即可使用生成功能。调用如下命令进入交互模式：

```powershell
& $py -m src.generate
```

支持的命令行参数：

```powershell
& $py -m src.generate "Once upon a time, a little fox" --seed 42
& $py -m src.generate "One day, Lily found" --next 5
```
