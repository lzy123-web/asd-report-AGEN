# 工作一 Clinical RAG 升级报告：稀疏 + 稠密双路召回 + Cross-Encoder 精排

## 1. 架构升级总览

[src/knowledge_base/pubmed_rag.py](../src/knowledge_base/pubmed_rag.py) 已从单阶段 TF-IDF 检索升级为完整的 **多阶段混合循证检索与精排管线**：

```text
Agent 2 Queries (4~6 条)
   ├── 临床噪声过滤（剔除与清醒态认知-运动/静息任务无关的睡眠 EEG、癫痫主病、动物模型及非 ASD 主病噪声文献，152/1135 篇）
   ├── 稀疏路：BM25Okapi（按 Query 轮询公平召回 Top-20）
   ├── 稠密路：BAAI/bge-small-en-v1.5（加载 RTX 4060 GPU 离线缓存 .npy 向量，按 Query 轮询召回 Top-20）
   ├── RRF 倒数排名融合（k = 60）→ 统一 Top-20 候选集
   ├── Cross-Encoder 精排（cross-encoder/ms-marco-MiniLM-L-6-v2，温度缩放 Sigmoid T=2.5，逐 Query×Doc 交叉注意力打分）
   └── Query 特异性 + 激活维度多样性配额 → 去重输出 Top-6 KnowledgeReference
```

### 核心新增能力
1. **6 维度完整覆盖（补齐 R1 与 Rest）**：
   - 在 `DIMENSION_KEYWORDS` 中补齐 R1 `gross_motor_laterality`（motor imitation / laterality / mu suppression / C3 / C4 / mirror neuron / praxis 等）与 Rest `resting_baseline`（resting-state / eyes open / baseline EEG / alpha peak / IAF / qEEG 等），加载 1,135 篇语料时动态补全维度标签。
   - 在 [home_guidance_cards.json](../src/knowledge_base/home_guidance_cards.json) 中同步新增 `Ref-HOME_07`（粗大运动镜像模仿与左右手协调）与 `Ref-HOME_08`（静息放松呼吸过渡）。
2. **RTX 4060 GPU 离线缓存索引**：
   - 离线构建脚本：[build_rag_index.py](../src/knowledge_base/build_rag_index.py) 在本机 `NVIDIA GeForce RTX 4060 Laptop GPU` 上仅耗时 **1.85 s** 完成全部 1,135 篇文献 384 维归一化向量编码，缓存至：
     - `outputs/phase2/asd_eeg_pubmed_corpus_baai_bge_small_en_v1_5_embeddings.npy`（形状 `(1135, 384)`）
     - `outputs/phase2/asd_eeg_pubmed_corpus_baai_bge_small_en_v1_5_embeddings.meta.json`（含语料 SHA-256 指纹与模型元数据，自动校验缓存一致性）
   - 两个本地模型已离线缓存在 `models/bge-small-en-v1.5` 与 `models/ms-marco-MiniLM-L-6-v2`（已加入 `.gitignore`），答辩现场可完全断网秒级加载。
3. **Phase 6 可控消融开关**：
   - `retrieve_literature(..., mode="tfidf_only" | "hybrid_no_rerank" | "hybrid_rerank", filter_clinical_noise=True|False)` 支持一键切换 3 种模式与噪声过滤开关，便于后续硕士论文 Phase 6 做定量消融实验。
4. **工作二精确反查接口（Schema 100% 向后兼容）**：
   - 保持 `ClinicalKnowledgeRetriever` 原有对外方法签名与 `KnowledgeReference` Schema 不变。
   - 新增 $O(1)$ 精准反查方法：`get_reference_by_id(ref_id)`、`get_references_by_ids(ref_ids)`、`get_knowledge_reference_by_id(ref_id)`，同时支持 `Ref-PMID_xxxx` 与 `Ref-HOME_xx`，供工作二 Verifier 直接核对原始摘要与结论。

---

## 2. 升级前后消融对比结果（RTX 4060 GPU 实测）

完整结果 JSON：[rag_upgrade_ablation.json](../outputs/phase2/rag_upgrade_ablation.json)（运行脚本：[eval_rag_ablation.py](../src/knowledge_base/eval_rag_ablation.py)）。

| 案例 | 模式 | GPU 检索耗时 | 睡眠噪声命中 | 癫痫噪声命中 | 非ASD/动物噪声 | 标题含 ASD 比例 | 激活维度覆盖率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DEMO_NOISY_STRESS_01` | 旧版 `tfidf_only`（无过滤） | 4.1 ms | **1** | 0 | 0 | 83.3% | 4/4 |
| `DEMO_NOISY_STRESS_01` | 新版 `hybrid_rerank` | 289.7 ms | **0** | **0** | **0** | **100.0%** | **4/4** |
| `DEMO_HOLDOUT_ASD_01` | 旧版 `tfidf_only`（无过滤） | 4.2 ms | **1** | 0 | **1**（川崎病） | 66.7% | 4/4 |
| `DEMO_HOLDOUT_ASD_01` | 新版 `hybrid_rerank` | 174.1 ms | **0** | **0** | **0** | **100.0%** | **4/4** |
| `DEMO_HOLDOUT_TD_01` | 旧版 `tfidf_only`（无过滤） | 4.0 ms | **1** | 0 | **1**（川崎病） | 50.0% | 4/4 |
| `DEMO_HOLDOUT_TD_01` | 新版 `hybrid_rerank` | 160.8 ms | **0** | **0** | **0** | **100.0%** | **4/4** |
| `SYNTH_R1_GROSS_MOTOR` | 旧版 `tfidf_only`（无过滤） | 3.1 ms | 0 | 0 | 0 | 66.7% | 1/1 |
| `SYNTH_R1_GROSS_MOTOR` | 新版 `hybrid_rerank` | 112.3 ms | **0** | **0** | **0** | 83.3% | **1/1** |
| `SYNTH_REST_BASELINE` | 旧版 `tfidf_only`（无过滤） | 3.9 ms | 0 | 0 | 0 | 83.3% | 2/2 |
| `SYNTH_REST_BASELINE` | 新版 `hybrid_rerank` | 105.5 ms | **0** | **0** | **0** | **100.0%** | **2/2** |

### 典型案例召回质量对比

#### 案例 A：`DEMO_NOISY_STRESS_01`
- **升级前误召回**：`Ref-PMID_31204192`（*Association of inattention with slow-spindle density in **sleep EEG** of children with ADHD*）高居第 2 位。
- **升级后 `hybrid_rerank` Top-6**（全部为 ASD 儿童清醒态 EEG/ERP/功能连接/运动控制/持续注意文献，0 睡眠/癫痫噪声）：
  1. `Ref-PMID_37172019` (*Resting-state EEG patterns of preschool-aged boys with autism spectrum disorder*)
  2. `Ref-PMID_37759914` (*Event-Related Desynchronization of MEG Alpha-Band Oscillations ... in Children with ASD*)
  3. `Ref-PMID_28542618` (*Early and late stage processing abnormalities in autism spectrum disorders: An ERP study*)
  4. `Ref-PMID_33677622` (*Improvement of brain functional connectivity in autism spectrum disorder ... virtual reality*)
  5. `Ref-PMID_27199719` (*Decreased Modulation of EEG Oscillations in High-Functioning Autism during a Motor Control Task*)
  6. `Ref-PMID_40293887` (*Electrophysiological Abnormalities Associated With Sustained Attention in Children With ADHD and ASD*)

#### 案例 B：`DEMO_HOLDOUT_ASD_01`
- **升级前误召回**：Top-6 中混入 3 篇无关文献——川崎病（`Ref-PMID_36680389`）、ADHD 睡眠纺锤波（`Ref-PMID_31204192`）与非快速眼动睡眠脑电（`Ref-PMID_29971757`）。
- **升级后 `hybrid_rerank` Top-6**（100% 精准对应 P300 潜伏期、反应时变异性、Theta 神经动力学、功能连接、学龄前执行功能与运动控制 ERD）：
  1. `Ref-PMID_27299750` (*P300 amplitude and latency in autism spectrum disorder: a meta-analysis*)
  2. `Ref-PMID_31566907` (*Increased Intra-Subject Variability of Reaction Times and Single-Trial ERP Components in Children With ASD*)
  3. `Ref-PMID_38703700` (*Clinical and neuropsychological correlates of theta-band functional excitation-inhibition ratio in autism: An EEG study*)
  4. `Ref-PMID_33677622` (*Improvement of brain functional connectivity in autism spectrum disorder ... virtual reality*)
  5. `Ref-PMID_31793795` (*Neural dynamics of executive function in cognitively able kindergarteners with autism spectrum disorders*)
  6. `Ref-PMID_27199719` (*Decreased Modulation of EEG Oscillations in High-Functioning Autism during a Motor Control Task*)

## 3. 自动化测试验证
- 新增测试文件：[tests/test_rag_hybrid.py](../tests/test_rag_hybrid.py)
- 全项目测试结果：`pytest -v` **18/18 全部通过**（涵盖 Phase 0、1、2、4、5 及混合 RAG 全部新增用例）。
