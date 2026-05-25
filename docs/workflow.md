# Workflow Diagrams

## 1. Core A/B Testing & Evaluation Flow

```mermaid
graph TD
    A[Dataset JSONL] -->|Load Samples| B(Experiment Runner)
    C[Prompt Registry] -->|Load Variants V1, V2| B
    B -->|Async Calls| D(Inference Engine / OpenAI)
    D -->|Responses| E(LLM-as-a-Judge Evaluator)
    E -->|Scores & Failure Labels| F(SQLite Storage)
    E -->|Metrics Logging| G(Weights & Biases)
    F --> H(Advanced Stats Engine)
    H -->|Wilcoxon, Bootstrap CI, Cohen's d| I[Rigorous Markdown Report]
```

## 2. Self-Evolving Failure Loop

```mermaid
graph TD
    A[(SQLite DB)] -->|Filter Failed Runs| B(Failure Analyzer)
    B -->|TF-IDF Embeddings| C{KMeans Clustering}
    C -->|Cluster 0: Tone| D(Cluster Profiling & Ranking)
    C -->|Cluster 1: Hallucination| D
    D -->|Rank by Severity & Frequency| E(Learning Store - History)
    E -->|Context Injection| F(Meta-Prompt Improver Agent)
    F -->|LLM Judge| G[Ranked Improvement Suggestions]
    G -->|Human Review| H(Deploy New Prompt Variant)
```

## 3. Lightweight SFT Exploration (Nanochat)

```mermaid
graph LR
    A[(SQLite DB)] -->|Filter High-Quality Runs > 0.9| B(Nanochat Pipeline)
    B -->|Reconstruct ChatML| C[SFT JSONL Dataset]
    C -->|Fine-Tune| D(Small Language Model e.g. Llama 3 8B)
    D -->|Compare Inference Costs| E($ Savings Estimate)
```
