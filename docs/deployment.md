# Deployment & Setup Guide

## 1. Local Development Setup
The project requires Python 3.11+.

```bash
git clone <your-repo-url>
cd prompt-ab-testing-sandbox
python -m venv venv
source venv/bin/activate  # venv\Scripts\activate on Windows
make install
```

### Environment Variables
Create a `.env` file in the root:
```env
OPENAI_API_KEY=sk-...
WANDB_API_KEY=...  # Optional
WANDB_PROJECT=prompt-ab-testing-sandbox
```

## 2. Running with Docker (Recommended for Production)
The easiest way to ensure a consistent environment is using Docker Compose.

```bash
docker-compose up --build
```
This will:
- Build the environment.
- Run any pending experiments defined in the default entry point.
- Launch the Streamlit dashboard at `http://localhost:8501`.

## 3. CI/CD Pipeline
The project includes a GitHub Actions workflow (`.github/workflows/ci.yml`) that triggers on every push to `main`. It performs:
- **Linting**: Ensures PEP8 compliance via `flake8`.
- **Formatting**: Validates code style via `black`.
- **Unit Testing**: Runs the `pytest` suite to ensure core logic (stats, inference, registry) remains intact.

## 4. Scaling the Sandbox
- **Inference**: Increase `max_concurrency` in the experiment YAML to scale throughput. The system uses `asyncio.Semaphore` to manage rate limits.
- **Storage**: For enterprise use, swap `SQLiteStorage` with a `PostgreSQL` implementation of `BaseStorage`.
- **Cache**: The `LRUCache` in the inference engine is currently in-memory. For distributed scaling, implement a Redis-backed cache.
