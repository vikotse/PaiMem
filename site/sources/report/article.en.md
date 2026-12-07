# PaiMem: Enhancing Long-Term Agent Memory with Complementary Evidence Selection

> Long-term memory must provide sufficient historical evidence for the current task within a limited context budget. As conversations accumulate, evidence can span sessions, fragments can depend on neighboring turns, and repeated facts can crowd out other information. PaiMem preserves original conversations, retrieves candidates through hybrid search, assesses relevance in context, and uses MemPursuit to select complementary evidence. This report describes the algorithms, offline improvement process, and deployment trade-offs, and discusses their effectiveness and limits using published evaluation results.

## Introduction

Agents performing tasks across sessions need to recover relevant information from past conversations. This may include user preferences, task progress, approaches already attempted, and additions or corrections to earlier requirements. History keeps growing, while model context remains constrained by length, latency, and cost. Reading memory therefore becomes a problem of organizing evidence under a budget.

Whether a record deserves a place in the output depends on its relationship to the question and on the records already selected. If the first few results repeat the same fact, another similar record adds less value. A lower-ranked clarification may supply a condition still missing from the answer.

PaiMem models long-term memory retrieval as query-conditioned contextual evidence selection. Starting from original conversations, it narrows the candidate pool by relevance, then selects evidence that can jointly support an answer. The open-source implementation configures ingestion, retrieval, reranking, selection, and output assembly separately, allowing each stage to be inspected independently.

## 1. Three Challenges in Reading Long-Term Memory

### 1.1 Future information needs are hard to predict at ingestion

Summarization and structured extraction can reduce storage and retrieval costs. Without knowing future queries, however, a system cannot easily determine which details must be preserved. A time reference, entity, scope restriction, or correction that seems incidental today may become decisive evidence later.

For example, a user tells an agent, “Keep only the conclusions for this version,” then adds, “This short version is only for today's demo; future experiment reports still need failure cases.” If the derived memory retains only “the user prefers concise reports,” it changes the scope of the original request.

PaiMem's basic ingestion pipeline preserves conversation fragments with their user, session, role, and timestamp metadata. It defers deciding how evidence should be used until query time. This improves traceability, while leaving more duplication for retrieval to handle and making indexing cost an explicit concern as history grows.

### 1.2 Locating a fragment and interpreting it need different context sizes

Fine-grained fragments help locate specific information, but ellipsis, references, and qualifying conditions often make them difficult to interpret alone. “Use the previous approach again this time” requires context to resolve both “this time” and “the previous approach.”

Expanding every fragment brings back more context, but can mix topics and shift an embedding toward the overall meaning of a conversation. PaiMem first retrieves small fragments, then adds neighboring content from the same session during reranking and selection.

### 1.3 Individual relevance must be considered alongside collective coverage

Long conversations often mention the same fact repeatedly. Ranking each fragment independently can place these records near the top, consuming a limited output budget. For questions requiring multiple conditions, the results may look highly relevant while still missing essential evidence.

![Figure 1. Repeated information and evidence coverage in relevance ranking](assets/en/01-evidence-gap.png)

Figure 1 illustrates this issue with example memories. Evaluating a result set requires examining which aspects of the question it covers and how much each additional fragment contributes. This motivates PaiMem's evidence selection stage after reranking.

## 2. PaiMem's Retrieval Pipeline

The default reading pipeline consists of hybrid retrieval, contextual reranking, complementary evidence selection, and output packing. Dense retrieval and BM25 provide semantic and lexical matches. Reciprocal Rank Fusion (RRF) combines their rankings using each candidate's position in the individual result lists.

![Figure 2. Retrieval and evidence assembly in PaiMem](assets/en/02-pipeline.png)

Dense retrieval finds semantically related records with different wording. BM25 complements it with matches for entity names, technical terms, and keywords. The fused candidates enter a reranker to assess their relevance to the current question. The current default uses MemReranker-4B and allows the model to read the candidate's neighboring context.

MemPursuit then selects within this pool. After adding a fragment, it re-estimates the portion of the query vector that the selected set has not explained. Output assembly expands neighboring context, removes overlapping coverage, and fills available slots with eligible candidates, returning original evidence for the downstream agent.

These stages have separate budgets. In the current default configuration, the reranking candidate parameter is 400 and the MemPursuit candidate parameter is 150; actual counts also depend on the internal top-k and available candidates. These are open-source presets, so reproductions should record the exact version and full configuration.

## 3. Small-to-Big Contextual Modeling

### 3.1 Bring context into candidate assessment

Small-to-Big first locates information through small fragments, then adds a larger context for subsequent assessment. PaiMem supports context expansion separately for reranking and MemPursuit. Neighboring context is drawn from the stored fragment order, with only fragments from the same session included in the window.

During reranking, the expanded text is scored against the query, letting the model use entities, time references, and scope conditions from the surrounding conversation. During MemPursuit, the expanded text is re-encoded into embeddings, which are then used to compute complementarity between candidates.

![Figure 3. Different roles of context in reranking, selection, and output](assets/en/03-context-stages.png)

The final output has its own window setting. Context used to assess candidates can therefore be adjusted independently of the text delivered to the agent. A need for more context at one stage does not require larger inputs everywhere.

### 3.2 Context benefits and additional cost

Expansion changes how models see each candidate. It can reveal conditions absent from an isolated fragment, while longer inputs increase reranking cost and remain subject to input-length limits.

When MemPursuit uses contextual vectors, candidate text must be re-encoded at query time. The selection algorithm itself does not call a generative model, but the additional embedding computation or API requests still belong in the total retrieval cost.

Window sizes need task-specific validation. Neighboring turns are not always on the same topic, and a fixed local window may miss supporting evidence from other sessions. Small-to-Big primarily improves local interpretation; cross-session evidence still depends on candidate retrieval and subsequent selection.

## 4. MemPursuit: Complementary Evidence Selection

### 4.1 Represent uncovered directions with a query reconstruction residual

MemPursuit originates from Recall What Is Missing: Composing Evidence from Long-Term Agent Memory. PaiMem adapts its fixed-budget NumPy implementation and integrates it with contextual representations and output packing.

The query and candidate vectors are first L2-normalized so that each has unit Euclidean norm. Let the query vector be $q$ and the matrix of selected candidates be $D_S$. The algorithm solves for nonnegative combination weights $a$ that sum to one, making the weighted combination of selected vectors as close as possible to the query.

The objective adds ridge regularization, a squared L2 penalty on the weights, to improve numerical stability. The parameter $\lambda$ controls the strength of this penalty.

$$
a^*=\underset{a\geq0,\;\mathbf{1}^{\top}a=1}{\arg\min}\;
\frac{1}{2}\lVert q-D_Sa\rVert_2^2+\frac{\lambda}{2}\lVert a\rVert_2^2
$$

The current residual is computed from this combination.

$$
r=q-D_Sa^*
$$

The next iteration selects the unselected candidate with the largest inner product with the residual. It then performs a fully corrective refit: after adding a candidate, it jointly optimizes the weights of all selected candidates again. The residual is updated using the new weights, and selection repeats until the fixed budget is reached.

![Figure 4. Residual updates and iterative selection in MemPursuit](assets/en/04-mempursuit.png)

This makes later selections depend on the evidence already chosen. A duplicate fragment similar to the query may contribute less to residual matching once its main direction has been explained. A fragment covering another direction may then be selected earlier.

The reconstruction residual is an indirect measure of query coverage in embedding space. Its usefulness depends on how well the embeddings express semantic relationships. It does not establish factual completeness, validate rules, or determine which conflicting statement is true.

### 4.2 A two-step example

Suppose a user asks an agent, “Why did the last report generation fail, and how was it fixed?” Retrieval returns three historical records, with a budget of two.

| Candidate | Historical record |
|---|---|
| M1 | The history supplied in one input exceeded the model's input-length limit. |
| M2 | All the history was sent at once; the input exceeded the limit and report generation failed. |
| M3 | The process was changed to retrieve relevant history for each question and generate the report section by section. |

M1 and M2 describe the cause, while M3 supplies the solution. To illustrate the calculation, use “cause” and “solution” as two example directions. Construct normalized vectors: query $q=(0.8,\,0.6)$, M1 and M2 both $(1,\,0)$, and M3 $(0,\,1)$.

In the first iteration, the candidates' inner products with the query are 0.8, 0.8, and 0.6. M1 and M2 tie, and candidate order selects M1. With only one selected item, its weight is one, giving the residual:

$$
r=(0.8,\,0.6)-(1,\,0)=(-0.2,\,0.6)
$$

In the second iteration, M2 has an inner product of −0.2 with the residual, while M3 has 0.6, so M3 is selected. M2 remains relevant to the original question, but repeats the main information already selected. M3 supplies the missing solution direction.

The algorithm then refits the weights for M1 and M3. Setting $\lambda=0$ for a simple hand calculation gives weights of 0.6 and 0.4. With the two-item budget reached, the system returns M1 and M3, covering the cause and solution respectively.

These vectors illustrate the computation. The actual system uses high-dimensional embeddings and residual matching to assess each candidate's contribution.

### 4.3 Relevance filtering and complementary selection

PaiMem first uses reranking to improve the candidate pool, then uses MemPursuit to organize evidence within it. Reranking controls pool membership and upstream order. Raw reranker scores do not directly become the combination weights in the optimization problem above.

Selection can only act on candidates already in the pool. Evidence lost during retrieval or reranking truncation cannot be recovered later. Tuning should therefore inspect both candidate-pool coverage and final-result coverage to identify where losses occur.

### 4.4 From selected fragments to final context

MemPursuit determines a fragment selection order; neighboring-context expansion and packing follow. Expanded windows of nearby selected fragments may cover the same message. PaiMem tracks covered fragments, avoids emitting a fragment twice, and fills remaining slots using eligible candidates.

Expansion can also introduce semantically similar neighbors, so effectiveness should be measured after packing. Returned scores retain upstream scoring information. Integrations should preserve the returned order rather than re-sort by score and change the evidence selection result.

## 5. Offline Improvement with Harness RSI

The harness connects retrieval, reranking, evidence selection, and other modules. Recursive Self-Improvement (RSI) repeatedly refines this framework using evaluation feedback, then uses the improved version for the next optimization round. PaiMem's offline tuning draws on ModularRSI's modular approach: an agent proposes and validates individual changes within a constrained scope, and evaluation feedback filters candidates over successive rounds.

Improvements to the full search pipeline can target parameters, module order, or local strategy code. The example below retrieves 400 candidates initially and returns 20, illustrating what a round can change and how evaluation guides subsequent iterations.

![Figure 5. Three types of Harness RSI changes and their shared evaluation process](assets/en/05-rsi.png)

### 5.1 Parameter search: choose the candidate count at each stage

Let the initial retrieval count be $m$, the final return count be $k$, and the number of intermediate processing stages be $n$. Let $c_i$ denote the candidates retained after stage $i$, determining the input size for the next stage. In a serial pipeline that only ranks and truncates, counts lie in $[k,m]$ and do not increase between stages:

$$
m\geq c_1\geq c_2\geq\cdots\geq c_n\geq k
$$

With three stages, a configuration can be written as `400 → 200 → 80 → 20`. Stage one processes 400 candidates and retains 200; stage two processes those 200 and retains 80; stage three selects 20 from the remaining 80. Adjusting intermediate cutoffs changes downstream coverage and computational cost.

Parameter-level RSI can use beam search. Each round retains several strong configurations and generates new candidates from them. Here are two single-parameter changes:

| Configuration | Candidate counts | Change in this round |
|---|---|---|
| Current | 400 → 200 → 80 → 20 | Comparison baseline |
| Candidate 1 | 400 → 300 → 80 → 20 | Increase stage-one retention from 200 to 300 |
| Candidate 2 | 400 → 200 → 120 → 20 | Increase stage-two retention from 80 to 120 |

Evaluate these configurations on the same development samples, comparing evidence recall, output length, and retrieval time. Among candidates satisfying the budget, retain the two best configurations and vary one parameter around each in the next round. Here, beam width = 2 means two configurations are retained for further expansion.

### 5.2 Order search: compare module arrangements

Processing order affects which evidence reaches later stages. Let A be lightweight reranking and B be contextual reranking. Compare these arrangements:

**Order 1**: lightweight reranking A → contextual reranking B → MemPursuit.

**Order 2**: contextual reranking B → lightweight reranking A → MemPursuit.

Both use the truncation schedule `400 → 200 → 80 → 20`. In order 1, A narrows the pool to 200 before B examines it. In order 2, B examines all 400 candidates before A filters them further.

When interfaces are compatible and latency constraints permit, applying the more expensive B earlier can test whether it preserves useful evidence that A would otherwise discard. Candidate arrangements are compared on the same data and protocol, and the full pipeline's performance determines whether the swap is retained.

### 5.3 Strategy changes: a coding agent edits a specific implementation

Another type of improvement targets a module's internal strategy. For example, instead of always concatenating one preceding and one following record at stage B, context could expand adaptively to resolve references and qualifying conditions within the same session, stopping at a semantic boundary or token limit.

This requires a coding agent to edit the context-construction function, implementing boundary detection, fragment selection, and concatenation. Cases involving references, corrections, and topic changes check the behavior and output interface before the same retrieval evaluation is run.

Evaluation determines whether the code change is retained. Per-question results and stage-level diagnostics help explain where gains came from and which problems remain. The next round can then refine a specific strategy starting from the validated version.

### 5.4 Filter candidate changes through a common evaluation process

All three change types follow candidate generation, evaluation, retention, and further iteration. Each candidate should change one specific item where possible to make effects easier to attribute. Development evaluation records annotated-evidence coverage and output length. Search diagnostics retain stage-level ranks, selection information, and final output positions to locate lost evidence.

Development data supports exploration and selection; independent validation checks whether improvements transfer. Final selection also considers end-to-end question answering. Model versions, configurations, data splits, and code versions should be saved with the results to keep candidate comparisons reproducible.

## 6. Experimental Results and Analysis

### 6.1 Local evidence recall comparison

The local experiment on the full LoCoMo-refined dataset compares PaiMem with a small2big variant of InvMem. Both use BAAI/bge-small-en-v1.5, top-k=100, and comparable returned text lengths.

| Method | Evidence Recall@100 |
|---|---:|
| InvMem (small2big variant) | 91.51% |
| PaiMem | 97.24% (+5.73 pp) |

pp denotes percentage points.

![Figure 6. Local LoCoMo-refined evidence recall and experimental conditions](assets/en/06-results.png)

Evidence Recall@100 computes the fraction of annotated evidence covered by the returned results for each question, then averages over questions with evidence annotations. The current tooling measures whether evidence text is covered in the returned content, so formatting and concatenation can affect the metric.

With comparable output lengths, this configuration retrieves more annotated evidence. The full-dataset aggregate includes development samples used for tuning and selection, and the overall comparison does not isolate each module's contribution. Answer accuracy requires separate end-to-end evaluation.

### 6.2 Official AML evaluation

PaiMem v0.1.0 scores 60.41 in the AML Cycle 2 open-source textual memory ranking, placing fourth among 89 entries.

The AML open-source track requires text-embedding-v4 for embeddings and gpt-4o-mini for LLM components, with no restriction on rerankers. This differs from the model configuration in the local recall experiment. The official score measures overall performance under a shared protocol; local experiments help analyze a particular retrieval pipeline. The two should be recorded and interpreted separately.

### 6.3 Ingestion and retrieval latency

The published latency test uses one LoCoMo-refined record, containing 21 Add requests and 138 questions. Embeddings run locally, and the reranker is served through vLLM. Both GPU configurations allocate approximately 20 GB of GPU memory to vLLM.

| GPU | Mean Add latency | Mean Search latency |
|---|---:|---:|
| A800 (80GB) | 0.1581 s/request | 3.5244 s/request |
| L4 (24GB) | 0.0380 s/request | 12.3927 s/request |

Search time covers memory retrieval; answer generation and judging are measured separately. These are average latencies for a given sample and configuration. High-concurrency deployments also need measurements of queuing, throughput, and tail latency.

## 7. Deployment Trade-offs and Further Directions

### 7.1 Control candidate scope and output length separately

More reranking candidates broaden detailed assessment but raise inference cost. Wider context windows can supply semantic conditions while increasing input length and the chance of mixing topics. Both require controlled comparisons on a fixed workload.

MemPursuit currently uses an item-count budget. Final token counts also depend on windows and packing rules, so experiments with the same top-k should compare output length as well. Evidence selection under an explicit token budget is a direction for further validation.

### 7.2 History size and indexing cost

The current implementation stores memories in SQLite and loads a user's candidate records for scoring. This supports straightforward deployment, reproduction, and diagnosis, but full reads and scoring become more expensive as a user's history grows.

Larger deployments should evaluate persistent indexes, approximate retrieval, and cache maintenance. Index changes can alter candidate-pool coverage, requiring the combination with contextual reranking and evidence selection to be assessed again.

### 7.3 Enable optional capabilities for specific problems

Query expansion, NEAR, role handling, conflict verification, and long-query processing are disabled in the current preset. NEAR (Neighborhood-Aware Residuals) constructs a reference direction from nearby memories and removes the projection along it, using residual representations to help distinguish similar memories. Enabling these capabilities should be informed by observed evidence omissions or memory confusion, alongside additional model calls, retrieval latency, and maintenance cost.

For example, a judgment question can separately retrieve supporting statements, denials, and scope restrictions or corrections to help examine apparent conflicts. This adds model calls and retrieval branches. Frequently updated data also requires attention to the maintenance cost of derived representations and caches.

PaiMem connects source preservation, contextual assessment, and complementary evidence selection so that each stage can be inspected and validated. Further research can explore token-budget allocation, indexing long histories, and modeling time and applicability.

PaiMem builds on InvMem's RAG and service implementation and adapts open-source components including MemPursuit and MemReranker. Component sources and licenses are listed in the repository.

## References

1. [PaiMem project homepage](../../index.html?lang=en)
2. [Official AML Cycle 2 results](https://agentmemoryleaderboard.ai/results/cycle-2/#academic-textual)
3. [MemPursuit paper](https://arxiv.org/abs/2610.15642) and [implementation](https://github.com/FengQi-HITSZ/MemPursuit)
4. [MemReranker model card](https://huggingface.co/IAAR-Shanghai/MemReranker-4B)
5. [ModularRSI](https://arxiv.org/abs/2609.14857)
6. [InvMem / vanilla-rag-memory](https://github.com/wenxiaof345-ctrl/vanilla-rag-memory)
