<h1 align="center">PaiMem</h1>

<p align="center">
  <strong>Long-Term Memory with Hybrid Retrieval and Context-Aware Evidence Selection</strong>
</p>

<p align="center">
  <a href="https://vikotse.github.io/PaiMem/"><img src="https://img.shields.io/badge/Website-PaiMem-2563eb?style=flat-square" alt="Project Homepage"></a>
  <a href="https://vikotse.github.io/PaiMem/report/"><img src="https://img.shields.io/badge/Technical-Report-0f766e?style=flat-square" alt="Technical Report"></a>
  <a href="https://deepwiki.com/vikotse/PaiMem"><img src="https://img.shields.io/badge/DeepWiki-Ask-7c3aed?style=flat-square" alt="Ask DeepWiki"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#1-quick-start">Quick start</a> ·
  <a href="#2-api-and-request-examples">API examples</a> ·
  <a href="#3-evaluation-results-and-reproduction">Evaluation results and reproduction</a>
</p>

---

PaiMem is a long-term memory retrieval framework for agents, combining hybrid retrieval with context-aware evidence selection. It retrieves passages from conversation history, reranks them with surrounding context, and uses MemPursuit to select complementary evidence.

- PaiMem v0.1.0 **placed 4th among 89 entries** on the AML Cycle 2 open-source Textual Memory leaderboard, with an overall score of 60.41. [Cycle 2 standings](https://agentmemoryleaderboard.ai/results/cycle-2/#academic-textual)
- In our local comparison on the full LoCoMo-refined dataset, Evidence Recall@100 rose from **91.51%** for our small2big variant of InvMem to **97.24%** for PaiMem (**+5.73 percentage points**), with similar returned text lengths. See [experimental conditions](#3-evaluation-results-and-reproduction).

![PaiMem overview: Add stores conversation chunks and vectors; Search combines hybrid retrieval, contextual reranking, and MemPursuit to return complementary evidence; offline RSI iteratively improves and validates the retrieval pipeline.](docs/assets/diagrams/framework-overview.en.png)

---

## Key Insights

PaiMem formulates long-term memory reading as **query-conditioned selection of contextual evidence**, guided by three principles:

- **Preserve source information; defer evidence composition**: Retain conversation details and provenance, determining their evidential role at query time to limit information loss from early compression.
- **Decouple retrieval and assessment granularity**: Locate information through fine-grained chunks, while assessing relevance and selecting evidence using context-enriched representations.
- **Account for both relevance and complementarity**: Assess candidate relevance through reranking, then select complementary evidence using MemPursuit’s query-reconstruction residual as a proxy for uncovered information.

SIRA query expansion, NEAR residual retrieval, role filtering, conflict-evidence checks, and long-question processing are optional. Search returns evidence; answer generation and judging are part of the separate evaluation workflow. See [strategy documentation](docs/configuration.md#algorithm-documentation).

---

## 1. Quick start

The default setup uses **remote embedding + MemReranker served locally through vLLM** and requires Bash on a **compatible Linux NVIDIA GPU host**. PaiMem defaults to Python 3.11. For macOS or a client using an existing reranker service, follow [remote deployment](docs/vllm.md#2-configure-the-memory-host).

```bash
git clone https://github.com/vikotse/PaiMem.git
cd PaiMem
cp -n configs/default.toml configs/config.local.toml
# Edit configs/config.local.toml before preparing the environment.
```

All three scripts read the same TOML. Fill these **four fields** in `configs/config.local.toml`:

| Field | What to enter |
|---|---|
| `service.api_key` | Choose your own memory-service secret; use it in API requests. |
| `embedding.remote.base_url` | Your embedding provider's actual API base URL, without `/embeddings`. |
| `embedding.remote.api_key` | Your embedding provider's API key. |
| `reranker.vllm.api_key` | Replace the placeholder with a secret of your choice, or explicitly set `api_key = ""` to disable API-key authentication. Do not leave the placeholder unchanged. |

Use the embedding model name accepted by your provider (the template uses `text-embedding-v4`) and set RPM/TPM to its quotas. `reranker.vllm.api_key` configures both vLLM and its client.

```bash
# Install/check uv and dependencies; prepare local embedding/reranker models and templates as configured.
bash scripts/setup_env.sh
# Terminal 1: start vLLM and leave it running; wait until it is ready.
bash scripts/start_vllm.sh
```

```bash
# Terminal 2, from the repository root:
bash start_svr.sh --check
bash start_svr.sh
```

No manual environment activation is needed. `--check` validates configuration and existing database compatibility without loading models or contacting services. See [configuration](docs/configuration.md) for local models, mirrors and strategy settings, and [vLLM deployment](docs/vllm.md) for readiness checks. When changing embedding models, use a [new database and re-ingest](docs/configuration.md#changing-embedding-models).

---

## 2. API and request examples

PaiMem stores conversations submitted to `/add` in SQLite. Retrieve evidence with `/search` using the same `user_id`. In another terminal, set `MEMORY_API_KEY` to the value of `service.api_key`:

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

Successful ingestion is immediately searchable. Search returns `{"data":[{"id":"...","content":"...","score":0.8,"created_at":"..."}]}`. Preserve the returned order when using MemPursuit or rank fusion; do not sort again by score.

Full parameters are available at your running service's `/docs`. See [API conventions](docs/configuration.md#api-conventions) for authentication, limits and idempotency, and [management endpoints](docs/configuration.md#runtime-configuration-and-management-endpoints) for runtime configuration and database cleanup.

---

## 3. Evaluation results and reproduction

We compared PaiMem with our small2big variant of InvMem on the full LoCoMo-refined dataset. InvMem ranked first on the [AML Cycle 1 open-source Textual Memory leaderboard](https://agentmemories.ai/results/cycle-1/#academic-textual).

| Retrieval system | Evidence Recall@100 |
|---|---:|
| InvMem (our small2big variant) | 91.51% |
| PaiMem | **97.24%** |

Both runs used `BAAI/bge-small-en-v1.5` for embeddings and `top_k=100`, and returned contexts of similar length. Evidence Recall@100 averages the fraction of annotated evidence covered by the top 100 results over questions with evidence labels; it does not measure answer accuracy. The full dataset includes samples used during tuning and configuration selection.

The quick-start profile uses `text-embedding-v4`. See [evaluation profiles](docs/evaluation.md#reported-results-and-evaluation-profiles) for local embedding settings, and the [evaluation guide](docs/evaluation.md) for data preparation, recall and end-to-end commands, and resume behavior.

### Harness RSI

Harness RSI iteratively improves retrieval strategies through parameter search, module reordering, and local strategy code edits. An agent proposes one change at a time, screens candidate strategies by evidence recall and returned text length, and selects the final pipeline based on end-to-end question-answering performance. This procedure draws on [ModularRSI](https://arxiv.org/abs/2609.14857); see the [technical report](https://vikotse.github.io/PaiMem/report/#section-6) for the process and examples.

### Efficiency

Latency was measured on **1 LoCoMo-refined record, 21 Add requests, and 138 questions**, using default parameters with **local embeddings** and vLLM reranking. The vLLM GPU memory budget was approximately **20 GB** on each GPU.

| GPU | Average Add latency (s/request) | Average Search latency (s/request) |
|---|---:|---:|
| NVIDIA A800 (80GB) | 0.1581 | 3.5244 |
| NVIDIA L4 (24GB) | 0.0380 | 12.3927 |

These results report mean request latency for this configuration and sample. Search latency measures memory retrieval and excludes downstream answer generation and judging.

---

## 4. Contributors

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

## 5. References

| Work | Use in PaiMem |
|---|---|
| [InvMem / vanilla-rag-memory](https://github.com/wenxiaof345-ctrl/vanilla-rag-memory) | Foundation for the RAG and service implementation |
| [MemPursuit — Recall What is Missing: Composing Evidence from Long-Term Agent Memory](https://github.com/FengQi-HITSZ/MemPursuit) | Adapted fixed-budget NumPy evidence selection |
| [SIRA](https://github.com/facebookresearch/sira) · [Paper](https://arxiv.org/abs/2605.06647) | Query expansion, DF filtering, and lexical augmentation |
| [NEAR: Neighborhood-Aware Residuals for Memory Retrieval](https://arxiv.org/abs/2610.13314) | Optional neighborhood-residual scoring |
| [MemReranker](https://huggingface.co/IAAR-Shanghai/MemReranker-4B) · [Paper](https://arxiv.org/abs/2605.06132) | Memory reranking model used by the default profile |
| [Agent Memory Leaderboard](https://github.com/AML-memory/agent-memory-leaderboard) | Evaluation protocol and external answer/judge pipelines |

For implementation details, see the [strategy documentation](docs/configuration.md#algorithm-documentation).

---

## 6. License

PaiMem is licensed under the [MIT License](LICENSE). See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for third-party licenses.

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

Machine-readable metadata is available in [CITATION.cff](CITATION.cff).
