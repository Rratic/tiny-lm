# TinyLM
使用 Python 3.12，如下设置环境：

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
```

## 训练与准备报告
首次使用时依次运行以下命令，这会进行：
- `src.prepare` 将 WikiText-2 数据下载并编码到 `data/`
- `src.experiments` 将权重和分词器保存到 `model/`，并将各组配置和日志写入 `results/`
- `src.compare --verify` 将对比表和注意力矩阵写入 `results/`
- `reporting.figures` 读取 `results/`，将图表写入 `figures/`

```powershell
& $py -m src.prepare
& $py -m src.experiments --part all
& $py -m src.compare --verify
& $py -m reporting.figures
```

## 生成
将训练结果写入 `model/` 后即可使用生成功能。调用如下命令进入交互模式：

```powershell
& $py -m src.generate
```

添加参数，显示最可能的 5 个下一词元：
```powershell
& $py -m src.generate "The city is located in" --next 5
```

由于本模型参数量较小、层数较少、数据量较小，只能大致体现出语法规律，可以参考 [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/pdf/2305.07759) 研究。
