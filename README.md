# Mini-MoE · 专家路由与负载均衡

| 角色 | 姓名 | 学号 | 负责模块 |
|---|---|---|---|
| [A](roles/A-data-model.md) | 待填 | 待填 | 数据与模型主干 |
| [B](roles/B-routing.md) | 待填 | 待填 | 路由、辅助损失与可视化 |
| [C](roles/C-training.md) | 待填 | 待填 | 训练框架、E1/E2 |
| [D](roles/D-evaluation.md) | 待填 | 待填 | 评测、E0/E3 |

稀疏路由可能让少数专家处理大部分输入。我们将固定模型初值和采样顺序，对比有无负载均衡损失时的专家负载变异系数和验证集困惑度。[设计文档](DESIGN.md)给出四组实验和统计口径。

## 本地快速验证

已验证 Windows、Python 3.12.10、PyTorch 2.14.1+cpu。在仓库根目录执行，已有兼容 PyTorch 的环境可跳过安装。演示使用本地合成数据和随机初始化的 Dense 模型，不下载数据或训练。

```powershell
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

示例输入为两条长度 16 的序列，输出 logits 形状为 (2, 16, 257)，辅助损失为 0，计数矩阵为 (4, 4)。测试覆盖固定种子、校验失败、标签右移、验证尾块、因果遮罩、专家接口，以及真实 MoE 的路由、梯度与 CV 口径（`tests/test_moe.py`）。

## C、D 的数据准备

两台机器各执行一次，或直接复制已生成的 data/tiny 目录。首条命令需要联网。第二条命令核对仓库清单，加载时还会复核文件哈希。

```powershell
python data.py
python -c "from pathlib import Path; import json; from data import load_split; p=Path('data/tiny'); assert json.loads((p/'manifest.json').read_text())==json.loads(Path('manifest.json').read_text()); print([len(load_split(p,k)) for k in ('train','validation')])"
```

使用 [TinyStories 固定版本](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) 的 TinyStories-train.txt 和 TinyStories-valid.txt，按结束标记切分，删除故事首尾空白，保留内部 UTF-8 字节并追加 256。按小端 uint16 写入，加载为 CPU long 张量。训练集 10,000 篇共 8,644,650 个 ID，验证集 500 篇共 403,920 个 ID。数据和权重不进 Git，数据使用条款见原数据集页面。

```python
import torch
from data import load_split, train_batch, validation_batches
from model import MiniLM

torch.manual_seed(42)
rng = torch.Generator().manual_seed(42)
train = load_split("data/tiny", "train")
valid = load_split("data/tiny", "validation")
model = MiniLM(top_k=0)
x, y = train_batch(train, batch_size=32, generator=rng)
logits, aux, counts = model(x)
batches = validation_batches(valid, batch_size=32)
```

训练采样器独立于模型，断点应保存 rng.get_state()。验证每次重新创建迭代器，长度 128 时覆盖 403,840 个目标。GPU 训练由 C、D 将模型和批次迁移到同一设备。

## B 的模型接口

4 层 Pre-LN，每层包含 4 头因果注意力和前馈残差。隐藏维度 128，Dense 前馈维度 512，使用 GELU。输入为字节与可学习位置嵌入之和，末端 LayerNorm 后投影到 257 类。

E0 使用 top_k=0，E1/E2 使用 1，E3 使用 2。非零时每层独立构造 `moe.MoE(dim=128, hidden=512, num_experts=4, top_k=...)`。每层接收 [B,S,128]，返回同形输出、未乘系数的标量辅助损失和同设备的四项整数计数。主干平均各层辅助损失并堆叠计数，训练入口负责乘系数。

## B：路由、辅助损失与路由分析

`moe.py` 实现每层独立的 4 专家稀疏路由。每层把第二个 LayerNorm 的输出展平为 T = B×S 行，经无偏置线性路由器 `Linear(128, 4)` 得到 4 个分数，对全部专家做 softmax 得到概率 p，再取 Top-K（E1/E2 为 1，E3 为 2）。每个专家是与 Dense FFN 相同的 `Linear(128,512) → GELU → Linear(512,128)`。

- 输出：`out_t = Σ_k p_{t,e_k} · FFN_{e_k}(x_t)`，权重直接取原始 softmax 概率 p，**不对 Top-K 选中项二次归一化**（Top-1 的权重是 p 而不是 1，路由器因此能通过门控权重获得语言建模梯度）。
- 对每层第 i 个专家：`fᵢ = 选中次数 / (T×K)`（Σᵢ fᵢ = 1），`Pᵢ = 全部 T 个 Token 上 p 的均值`。
- 辅助损失：`L_bal = 4 × Σᵢ fᵢ Pᵢ`。fᵢ 来自离散计数，不参与求导（detach）；Pᵢ 保留梯度。每层返回未乘 α 的 L_bal，主干对四层取均值，训练入口乘 α（E1 取 0；E0 为 Dense，辅助损失为 0）。
- 计数：每层返回长度 4 的长整型计数，之和恒为 B×S×K；未被选中的专家跳过计算、不报错，每次前向独立统计。

路由数据流：

```
x [B,S,128] ─► 展平 [T,128] ─► 路由器 Linear(128→4) ─► softmax p ─► Top-K
                                                                  │
        ┌──────────────────┬──────────────────┬──────────────────┤
        ▼                  ▼                  ▼                  ▼
    专家 0 FFN          专家 1 FFN          专家 2 FFN          专家 3 FFN
        └──────────────────┴───── 按原始概率 p 加权、按原位置累加 ─┘
                                                   │
                ┌──────────────────────────────────┴───────────────┐
                ▼                                                  ▼
         out [B,S,128]                              counts → fᵢ, p → Pᵢ ⇒ L_bal = 4 Σ fᵢPᵢ
```

`tests/test_moe.py` 用少量合成张量与单次反向传播验证（不更新参数）：接口形状与计数守恒、空专家、分组实现与逐 Token 参考实现在固定输入下数值一致、Top-1 原始概率加权、关闭辅助损失后 Top-1 路由器每行仍有非零梯度、辅助损失的解析梯度（仅经 Pᵢ 回传），以及 CV 口径（四专家均分 CV = 0，单专家独占 CV = √3，按层计算后再对四层平均，不合并不同层的专家）。

### 路由分析脚本

C、D 产出 `runs/E编号/seed编号/metrics.csv` 后，运行：

```powershell
python analyze_routing.py --runs runs --out figures
```

脚本只读取验证行（验证计数覆盖整个固定验证集），跳过 E0 Dense 的空计数，输出：

- `figures/routing_summary.csv`：每个 run 最后验证步的 CV（四层平均与逐层）、逐层专家占比 fᵢ、最忙专家占比及其所在层；
- `figures/routing_heatmap.png`：逐层专家占比热力图（行=层，列=专家，红框标出最忙专家）；
- `figures/routing_cv.png`：验证集路由 CV 随步数变化曲线（E1/E2/E3 各一条）。

**核心结论**：待 C、D 的 E1–E3 验证日志到位后，依据上述两张路由图与汇总表补充（E1 的自然路由是否均衡、E2 加入 α=0.01 后 CV 与 PPL 如何变化）。

## 实验状态与参考

当前完成数据、主干与 MoE 路由的 CPU 验证（含路由分析脚本，已用模拟日志验证出图）。待 C、D 提交日志后核对版本、步数和目标数，再补充结果表与图。模型从零初始化，无预训练权重。

- [Switch Transformers](https://arxiv.org/abs/2101.03961) 提供路由与均衡损失的参考。
- [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) 提供张量和神经网络组件，采用 BSD 风格许可证。
