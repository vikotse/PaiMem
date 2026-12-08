<h1 align="center">PaiMem</h1>

<p align="center">
  <strong>基于混合检索与上下文感知证据选择的长期记忆</strong>
</p>

<p align="center">
  <a href="https://vikotse.github.io/PaiMem/"><img src="https://img.shields.io/badge/Website-PaiMem-2563eb?style=flat-square" alt="项目主页"></a>
  <a href="https://vikotse.github.io/PaiMem/report/"><img src="https://img.shields.io/badge/Technical-Report-0f766e?style=flat-square" alt="技术报告"></a>
  <a href="https://deepwiki.com/vikotse/PaiMem"><img src="https://img.shields.io/badge/DeepWiki-Ask-7c3aed?style=flat-square" alt="向 DeepWiki 提问"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#1-快速开始">快速开始</a> ·
  <a href="#2-接口与请求示例">API 示例</a> ·
  <a href="#3-评测结果与复现">评测结果与复现</a>
</p>

---

PaiMem 是一个面向 Agent 的长期记忆检索框架，结合混合检索与上下文感知的证据选择。它从历史对话中召回片段，结合相邻上下文重排，并通过 MemPursuit 选择互补证据。

- 在 AML 第二期文本记忆赛道的 89 个参评开源方案中，PaiMem v0.1.0 以 60.41 分的综合成绩**排名第 4**。[第二期榜单](https://agentmemoryleaderboard.ai/results/cycle-2/#academic-textual)
- 在 LoCoMo-refined 全量数据的本地对照中，返回文本长度相近时，Evidence Recall@100 从团队修改的 InvMem small2big 版的 **91.51%** 提升至 PaiMem 的 **97.24%**（**+5.73 个百分点**）。详见[实验条件](#3-评测结果与复现)。

![PaiMem 全流程：Add 保存对话片段与向量；Search 通过混合检索、上下文重排和 MemPursuit 返回互补证据；离线 RSI 通过迭代评测与验证改进检索流程。](docs/assets/diagrams/framework-overview.zh-CN.png)

---

## 核心思路

PaiMem 将长期记忆读取建模为**查询条件下的上下文证据选择**，遵循三个原则：

- **保留原始信息，延后证据组织**：保留对话细节与来源，在查询时确定证据的用途，降低预先压缩造成的信息损失。
- **解耦检索粒度与判断粒度**：以细粒度片段定位信息，以上下文扩展后的表示进行相关性判断和证据选择。
- **联合考虑相关性与互补性**：通过重排评估候选相关性，并以 MemPursuit 的查询重构残差作为未覆盖信息的代理，选择补充性证据。

SIRA 查询扩展、NEAR 残差检索、角色过滤、冲突证据核验和长问题处理均为可选策略。Search 返回证据，回答生成与裁判属于独立评测流程。各策略细节见 [策略文档](docs/configuration.zh-CN.md#算法说明)。

---

## 1. 快速开始

默认方案为 **remote embedding + 在本机通过 vLLM 部署 MemReranker**，需要在**兼容的 Linux NVIDIA GPU 机器**上使用 Bash。PaiMem 默认使用 Python 3.11。macOS 或连接已有重排服务的客户端请参考[远程部署](docs/vllm.zh-CN.md#2-配置记忆服务机器)。

```bash
git clone https://github.com/vikotse/PaiMem.git
cd PaiMem
cp -n configs/default.toml configs/config.local.toml
# 编辑 configs/config.local.toml，再准备环境。
```

三个脚本统一读取一份 TOML。请填写 `configs/config.local.toml` 中以下 **4 个字段**：

| 字段 | 填写内容 |
|---|---|
| `service.api_key` | 自行设置的记忆服务访问密钥，调用记忆 API 时使用。 |
| `embedding.remote.base_url` | embedding 供应商的实际 API 地址，不附加 `/embeddings`。 |
| `embedding.remote.api_key` | embedding 供应商的 API 密钥。 |
| `reranker.vllm.api_key` | 将占位符替换为自行设置的密钥，或明确填写 `api_key = ""` 关闭 API key 鉴权，不能保留占位符。 |

`embedding.remote.model` 使用供应商支持的模型名（模板为 `text-embedding-v4`），RPM/TPM 按供应商配额填写。`reranker.vllm.api_key` 同时用于 vLLM 服务端与 PaiMem 客户端。

```bash
# 安装/检查 uv、安装依赖，并按配置准备本地 embedding、重排模型及所需模板。
bash scripts/setup_env.sh
# 终端 1：启动 vLLM，保持运行并等待模型就绪。
bash scripts/start_vllm.sh
```

```bash
# 终端 2，在仓库根目录执行：
bash start_svr.sh --check
bash start_svr.sh
```

无需手动激活环境。`--check` 校验配置及已有数据库的兼容性，不加载模型或调用服务。本地模型、镜像及策略设置见[配置说明](docs/configuration.zh-CN.md)，模型就绪验证见[vLLM 部署](docs/vllm.zh-CN.md)。更换 embedding 模型时，需[新建数据库并重新入库](docs/configuration.zh-CN.md#更换-embedding-模型)。

---

## 2. 接口与请求示例

PaiMem 将 `/add` 写入的对话保存在 SQLite 中；调用 `/search` 时使用相同的 `user_id` 检索证据。在另一个终端中，将 `MEMORY_API_KEY` 填为 `service.api_key` 的相同值：

```bash
export MEMORY_BASE_URL='http://127.0.0.1:8000'
export MEMORY_API_KEY='YOUR_MEMORY_SERVICE_KEY'

curl --fail "$MEMORY_BASE_URL/health"

curl --fail "$MEMORY_BASE_URL/add" \
  -H "X-Api-Key: $MEMORY_API_KEY" -H 'Content-Type: application/json' \
  -d '{"request_id":"demo:1","user_id":"demo","session_id":"session:1","messages":[{"role":"user","timestamp":1704067200000,"content":"My favorite drink is green tea."}]}'

curl --fail "$MEMORY_BASE_URL/search" \
  -H "X-Api-Key: $MEMORY_API_KEY" -H 'Content-Type: application/json' \
  -d '{"query":"What is my favorite drink?","user_id":"demo","top_k":10}'
```

写入成功后立即可检索。Search 返回 `{"data":[{"id":"...","content":"...","score":0.8,"created_at":"..."}]}`。使用 MemPursuit 或排名融合时应保留返回顺序，不要再按 score 排序。

完整参数可在运行中服务的 `/docs` 查看。鉴权、返回上限和幂等行为见[接口约定](docs/configuration.zh-CN.md#接口约定)，运行时配置与数据库清理见[管理接口](docs/configuration.zh-CN.md#运行时配置与管理接口)。

---

## 3. 评测结果与复现

我们在 LoCoMo-refined 全量数据上对比 PaiMem 与团队修改的 InvMem small2big 版。InvMem 是 [AML 第一期文本记忆开源方案榜](https://agentmemories.ai/results/cycle-1/#academic-textual)的冠军。

| 检索方案 | Evidence Recall@100 |
|---|---:|
| InvMem（团队修改的 small2big 版） | 91.51% |
| PaiMem | **97.24%** |

两组均使用 `BAAI/bge-small-en-v1.5` 作为嵌入模型，设置 `top_k=100`，返回文本长度相近。Evidence Recall@100 按题计算前 100 条结果对标注证据的覆盖比例，再对有证据标注的问题取平均；该指标不等同于回答准确率。全量数据包含调优和选型时使用的样本。

快速开始的预设使用 `text-embedding-v4`。本地 embedding 设置见[评测配置说明](docs/evaluation.zh-CN.md#已公布结果与评测配置)，数据准备、Recall 与端到端命令及续跑说明见[评测复现](docs/evaluation.zh-CN.md)。

### Harness RSI

Harness RSI 通过参数搜索、模块顺序调整和局部策略代码修改，迭代优化检索策略。Agent 每轮提出单项改动，根据证据召回率和返回文本长度筛选候选方案，再结合端到端问答效果确定最终流程。这一方法借鉴了 [ModularRSI](https://arxiv.org/abs/2609.14857)，具体过程与示例见[技术报告](https://vikotse.github.io/PaiMem/report/#section-6)。

### 效率对比

延迟评测使用 **1 条 LoCoMo-refined record、21 次 Add 请求和 138 个问题**，采用默认参数并切换为**本地 embedding**，通过 vLLM 部署重排模型；两种 GPU 的 vLLM 显存预算均约为 **20 GB**。

| GPU | 平均 Add 延迟（秒/请求） | 平均 Search 延迟（秒/请求） |
|---|---:|---:|
| NVIDIA A800 (80GB) | 0.1581 | 3.5244 |
| NVIDIA L4（24GB） | 0.0380 | 12.3927 |

以上为本次配置与样本下的平均请求延迟。Search 延迟衡量记忆检索过程，不包含下游回答生成与评判。

---

## 4. 贡献者

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/vikotse">
        <img src="docs/assets/contributors/vikotse.svg" width="80" height="80" alt="vikotse"/><br/>
        vikotse
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Vicky-shi">
        <img src="docs/assets/contributors/Vicky-shi.svg" width="80" height="80" alt="Vicky-shi"/><br/>
        Vicky-shi
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/nicole0220">
        <img src="docs/assets/contributors/nicole0220.svg" width="80" height="80" alt="nicole0220"/><br/>
        nicole0220
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/hiudawn">
        <img src="docs/assets/contributors/hiudawn.svg" width="80" height="80" alt="hiudawn"/><br/>
        hiudawn
      </a>
    </td>
  </tr>
</table>

---

## 5. 参考工作

| 工作 | 本项目使用方式 |
|---|---|
| [InvMem / vanilla-rag-memory](https://github.com/wenxiaof345-ctrl/vanilla-rag-memory) | 基础 RAG 与服务实现的来源 |
| [MemPursuit — Recall What is Missing: Composing Evidence from Long-Term Agent Memory](https://github.com/FengQi-HITSZ/MemPursuit) | 改编固定预算 NumPy 证据选择算法 |
| [SIRA](https://github.com/facebookresearch/sira) · [论文](https://arxiv.org/abs/2605.06647) | 查询扩展、DF 过滤及词法增强适配 |
| [NEAR: Neighborhood-Aware Residuals for Memory Retrieval](https://arxiv.org/abs/2610.13314) | 可选邻域残差评分实现 |
| [MemReranker](https://huggingface.co/IAAR-Shanghai/MemReranker-4B) · [论文](https://arxiv.org/abs/2605.06132) | 默认预设使用的记忆重排序模型 |
| [Agent Memory Leaderboard](https://github.com/AML-memory/agent-memory-leaderboard) | 评测协议与外部 answer/judge pipeline |

各策略在 PaiMem 中的实现见 [策略文档](docs/configuration.zh-CN.md#算法说明)。

---

## 6. License

PaiMem 采用 [MIT License](LICENSE)。第三方组件许可见[第三方说明](THIRD_PARTY_NOTICES.zh-CN.md)。

---

## 7. Citation

```bibtex
@software{paimem2026,
  author = {Xie, Weijian and Shi, Lihui and Zhang, Xinyue and Gao, Xiaodong},
  title = {PaiMem: Long-Term Memory with Hybrid Retrieval and Context-Aware Evidence Selection},
  year = {2026},
  url = {https://github.com/vikotse/PaiMem}
}
```

机器可读引用见 [CITATION.cff](CITATION.cff)。
