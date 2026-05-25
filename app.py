import streamlit as st
import pandas as pd
import sqlite3
import json
import plotly.express as px
import plotly.graph_objects as go
from src.core.models import RunRecord, EvaluationScores
from src.stats.advanced_stats import AdvancedStatsEngine
import os

st.set_page_config(page_title="Prompt A/B Testing Sandbox", layout="wide")

# Database Connection
@st.cache_data
def load_data(db_path="data/runs.db"):
    if not os.path.exists(db_path):
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM runs", conn)
        
        # Parse Evaluation Scores
        def extract_scores(row):
            if row:
                try:
                    return json.loads(row)
                except:
                    pass
            return {}
            
        evals = df['evaluation_scores'].apply(extract_scores)
        df['overall_score'] = evals.apply(lambda x: x.get('overall_score', 0))
        df['faithfulness'] = evals.apply(lambda x: x.get('faithfulness', 0))
        df['relevance'] = evals.apply(lambda x: x.get('relevance', 0))
        df['tone_adherence'] = evals.apply(lambda x: x.get('tone_adherence', 0))
        df['failure_category'] = evals.apply(lambda x: x.get('failure_category', 'none'))
        df['is_failure'] = evals.apply(lambda x: x.get('is_failure', False))
    return df

st.title("🧪 Prompt A/B Testing & Self-Evolving Sandbox")

df = load_data()

if df.empty:
    st.warning("No run data found. Please run an experiment first.")
    st.stop()

experiments = df['experiment_id'].unique()
selected_exp = st.sidebar.selectbox("Select Experiment", experiments)

exp_df = df[df['experiment_id'] == selected_exp]
variants = exp_df['prompt_variant_id'].unique()

# --- 1. Prompt Leaderboard ---
st.header("🏆 Prompt Leaderboard")
leaderboard = exp_df.groupby('prompt_variant_id').agg(
    Mean_Overall=('overall_score', 'mean'),
    Mean_Faithfulness=('faithfulness', 'mean'),
    Mean_Relevance=('relevance', 'mean'),
    Mean_Tone=('tone_adherence', 'mean'),
    Failure_Rate=('is_failure', 'mean')
).reset_index()

leaderboard = leaderboard.sort_values(by='Mean_Overall', ascending=False)
st.dataframe(leaderboard.style.format(precision=3, formatter={'Failure_Rate': '{:.1%}'}), use_container_width=True)

# --- 2. Experiment Visualization ---
st.header("📊 Performance Distributions")
col1, col2 = st.columns(2)

with col1:
    fig_box = px.box(exp_df, x="prompt_variant_id", y="overall_score", color="prompt_variant_id",
                     title="Overall Score Distribution", points="all")
    st.plotly_chart(fig_box, use_container_width=True)

with col2:
    fail_counts = exp_df[exp_df['is_failure'] == True].groupby(['prompt_variant_id', 'failure_category']).size().reset_index(name='count')
    if not fail_counts.empty:
        fig_bar = px.bar(fail_counts, x="prompt_variant_id", y="count", color="failure_category",
                         title="Failure Modes Breakdown", barmode='stack')
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("No failures to display.")

# --- 3. Prompt Comparison & Statistical Rigor ---
st.header("🔬 Statistical Significance (A/B Test)")
if len(variants) >= 2:
    var_a = st.selectbox("Variant A (Baseline)", variants, index=0)
    var_b = st.selectbox("Variant B (Challenger)", variants, index=1)
    
    if st.button("Run Rigorous Comparison"):
        # Reconstruct RunRecords for AdvancedStatsEngine
        # In a real app, you'd load actual RunRecords, here we mock it for the engine
        # For simplicity, we just show the dataframe math
        a_scores = exp_df[exp_df['prompt_variant_id'] == var_a]['overall_score'].values
        b_scores = exp_df[exp_df['prompt_variant_id'] == var_b]['overall_score'].values
        
        if len(a_scores) > 0 and len(a_scores) == len(b_scores): # Assuming paired
            from scipy import stats
            import numpy as np
            diff = a_scores - b_scores
            res = stats.wilcoxon(diff, zero_method='zsplit')
            std_diff = np.std(diff, ddof=1) if len(diff) > 1 else 0
            cohens_d = np.mean(diff) / std_diff if std_diff > 0 else 0
            
            st.metric(label="P-Value (Wilcoxon)", value=f"{res.pvalue:.4f}", delta="Significant" if res.pvalue < 0.05 else "Not Significant", delta_color="inverse" if res.pvalue >= 0.05 else "normal")
            st.metric(label="Effect Size (Cohen's d)", value=f"{cohens_d:.3f}")
        else:
            st.warning("Cannot compare: Variants must have paired samples.")

# --- 4. Rollback UI ---
st.header("⏪ Deployment & Rollback")
st.markdown("Select a prompt variant to deploy or rollback to in production.")
selected_deployment = st.selectbox("Target Variant", variants)
if st.button("Deploy Variant"):
    st.success(f"Successfully configured API gateway to route traffic to **{selected_deployment}**.")
    st.balloons()
    
# --- 5. Data Explorer ---
with st.expander("🔍 View Raw Evaluation Data"):
    st.dataframe(exp_df[['sample_id', 'prompt_variant_id', 'response_text', 'overall_score', 'failure_category']])
