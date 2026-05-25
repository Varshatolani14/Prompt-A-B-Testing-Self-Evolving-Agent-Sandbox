# Technical Interview Preparation

This document prepares you for deep technical dives into the architecture and decisions made in this project during a Senior AI Engineering interview.

## 1. Architectural Decisions

### Q: Why did you choose Agglomerative Clustering over KMeans for failure analysis?
**A:** KMeans requires pre-defining the number of clusters ($K$). In failure analysis, we don't know how many distinct failure modes exist. KMeans also performs poorly when $N$ (number of failures) is very small. Agglomerative Clustering with a distance threshold (0.5 cosine distance) allows the system to discover a natural number of clusters and is far more robust for small-to-medium datasets.

### Q: How do you handle the brittleness of LLM JSON outputs?
**A:** We use OpenAI's native JSON mode (`response_format={"type": "json_object"}`). This forces the model's token sampling to adhere to valid JSON syntax at the inference level, eliminating the need for brittle regex parsing or high-retry loops for malformed strings.

### Q: Explain your caching strategy.
**A:** We implement a bounded `LRUCache` (Least Recently Used) in the `OpenAIInferenceEngine`. Every request is hashed (`SHA-256`) based on the messages and model configuration. This ensures that identical runs are nearly free and deterministic, while the boundary prevents memory exhaustion (OOM) during large-scale prompt sweeps.

## 2. Machine Learning & Statistics

### Q: Why use the Wilcoxon signed-rank test instead of a T-test?
**A:** LLM evaluation scores (like faithfulness) are strictly bounded between 0.0 and 1.0. They rarely follow a normal distribution—they are often heavily skewed or binary. The Wilcoxon test is non-parametric and makes fewer assumptions about the underlying distribution, making it more statistically valid for bounded ML metrics.

### Q: What is the purpose of the Holm-Bonferroni correction in your stats engine?
**A:** When you test multiple hypotheses (e.g., comparing 5 metrics across 3 variants), the probability of finding a "significant" result by pure chance increases (the Multiple Comparisons Problem). Holm-Bonferroni adjusts the p-value thresholds to control the Family-Wise Error Rate, ensuring we don't ship "improvements" that are actually just statistical noise.

## 3. Production Readiness

### Q: How does this system handle API rate limits?
**A:** The system uses `asyncio` for high throughput but wraps all calls in a `Semaphore` (controlled by `max_concurrency` in the config). Additionally, it uses the `tenacity` library to implement exponential backoff retries specifically for 429 (Rate Limit) and 5xx (Server Error) responses.
