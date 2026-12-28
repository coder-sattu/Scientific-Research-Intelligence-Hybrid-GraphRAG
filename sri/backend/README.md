# Backend

See the project [README](../README.md) for setup, CPU/GPU configuration, ingestion, tests and API.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or cu124
pip install -r requirements.txt
cp .env.example .env
python -m scripts.ingest
uvicorn app.main:app --port 8000
pytest
```
