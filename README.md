# MiniGPT · 字符级诗歌生成

从零实现的字符级 GPT 语言模型，附带 Gradio 可视化界面：训练、生成、注意力与隐藏状态可视化一站完成。模型结构不依赖现成 LLM 框架，Attention、Transformer Block、训练循环与自回归采样全部手写。

![界面截图](docs/screenshot.png)

## 模型结构

| 组件 | 实现 |
| --- | --- |
| Tokenizer | 字符级，词表由语料自动构建 |
| Embedding | Token Embedding + Positional Embedding |
| Attention | Causal Self-Attention（因果掩码，多头，4 heads） |
| Block | Pre-Norm Transformer Block × 2，残差连接，Dropout 0.1 |
| FFN | 4 倍扩展的 MLP + GELU |
| 上下文 | block_size = 32，n_embd = 128 |
| 采样 | Temperature + Top-K 自回归生成 |

## 功能

- **训练**：界面内一键训练，实时 loss 曲线（Plotly），train/val 分割 90/10
- **生成**：输入提示词，调节 temperature / top-k / 生成长度
- **可视化**：注意力权重热力图、隐藏状态、下一 token 概率分布
- **Checkpoint**：训练结果保存至 `gongshilab/checkpoints/`，仓库内附带一份已训练权重可直接生成

## 快速开始

```bash
git clone https://github.com/usushio-n/minigpt.git
cd minigpt
pip install -r requirements.txt
python gongshilab/app.py
```

浏览器打开 Gradio 输出的本地地址即可。无 GPU 时自动使用 CPU，小模型训练可接受。

## 语料

训练语料放在 `gongshilab/data/*.txt`，启动时自动合并并构建词表。替换为自己的文本即可训练不同风格的模型，建议语料至少几千字符。

仓库附带的 `poems.txt` 为中文现代诗歌风格语料。

## 项目结构

```
minigpt/
├── gongshilab/
│   ├── app.py                  # 模型、训练、生成与 Gradio 界面（单文件）
│   ├── data/poems.txt          # 训练语料
│   └── checkpoints/            # 模型权重
├── docs/screenshot.png
└── requirements.txt
```

## 说明

这是一个学习型项目，目标是把 GPT 的核心机制（QKV、因果掩码、残差、采样策略）从公式落到可运行代码，并通过可视化观察模型内部状态。模型规模刻意保持小，方便在消费级硬件上完整跑通训练到生成的闭环。
