import asyncio
from typing import List, Dict, Any
from sklearn.cluster import AgglomerativeClustering
from src.core.models import RunRecord, FailureCluster
from src.core.interfaces import BaseInferenceEngine
from src.runner.inference import OpenAIInferenceEngine
from src.core.logger import get_logger
import numpy as np
import re
from collections import Counter

logger = get_logger(__name__)

class FailureAnalyzer:
    def __init__(self, inference_engine: BaseInferenceEngine = None, distance_threshold: float = 0.5):
        self.engine = inference_engine or OpenAIInferenceEngine()
        self.distance_threshold = distance_threshold
        
    def _extract_keywords(self, texts: List[str], top_n: int = 3) -> List[str]:
        words = []
        for text in texts:
            words.extend(re.findall(r'\b[a-z]{4,}\b', text.lower()))
        stop_words = {"this", "that", "with", "from", "your", "what", "have", "been"}
        filtered = [w for w in words if w not in stop_words]
        counts = Counter(filtered)
        return [w for w, _ in counts.most_common(top_n)]
        
    async def analyze_failures(self, runs: List[RunRecord], variant_id: str) -> List[FailureCluster]:
        """
        Detects low-quality outputs, embeds them semantically using OpenAI, 
        clusters them, automatically labels categories, and ranks failures.
        """
        failed_runs = [
            r for r in runs 
            if r.prompt_variant_id == variant_id and r.evaluation and r.evaluation.is_failure
        ]
        
        if not failed_runs:
            logger.info(f"No failures found for variant {variant_id}.")
            return []
            
        # Generate Text Embeddings for Failures (Semantic)
        texts = []
        for r in failed_runs:
            reasoning = r.evaluation.details.get("reasoning", "")
            query = r.input_variables.get("user_query", "")
            text = f"Query: {query} | Response: {r.response_text} | Reasoning: {reasoning}"
            texts.append(text)
            
        # Fetch dense embeddings
        embeddings = await self.engine.get_embeddings(texts)
        X = np.array(embeddings)
        
        # Agglomerative Clustering (doesn't require forcing N < K like KMeans)
        # For very small N, just group everything into 1 cluster
        if len(failed_runs) < 2:
            labels = np.zeros(len(failed_runs), dtype=int)
            n_clusters = 1
        else:
            clustering = AgglomerativeClustering(
                n_clusters=None, 
                distance_threshold=self.distance_threshold, 
                metric='cosine', 
                linkage='average'
            )
            labels = clustering.fit_predict(X)
            n_clusters = len(set(labels))
        
        clusters = []
        for i in range(n_clusters):
            cluster_runs = [failed_runs[idx] for idx, label in enumerate(labels) if label == i]
            if not cluster_runs:
                continue
                
            categories = [r.evaluation.failure_category for r in cluster_runs if r.evaluation.failure_category]
            dominant_category = max(set(categories), key=categories.count) if categories else "mixed_errors"
            
            avg_score = np.mean([r.evaluation.overall_score for r in cluster_runs])
            severity = 1.0 - avg_score
            
            cluster_texts = [texts[idx] for idx, label in enumerate(labels) if label == i]
            keywords = self._extract_keywords(cluster_texts)
            
            cluster = FailureCluster(
                cluster_id=i,
                name=f"[{dominant_category.upper()}] Keywords: {', '.join(keywords)}",
                description=f"Frequency: {len(cluster_runs)} runs. Severity: {severity:.2f}. Keywords: {', '.join(keywords)}",
                sample_runs=cluster_runs,
                suggested_improvements=[]
            )
            
            setattr(cluster, 'severity', severity)
            setattr(cluster, 'frequency', len(cluster_runs))
            
            clusters.append(cluster)
            
        # Rank by severity and frequency
        clusters.sort(key=lambda x: (getattr(x, 'severity', 0), getattr(x, 'frequency', 0)), reverse=True)
        
        logger.info(f"Generated and ranked {len(clusters)} semantic failure clusters for variant {variant_id}.")
        return clusters
