# Quick Start Guide

## 1. Install

```bash
cd SWEBench-Eval

# Install with uv (recommended)
uv sync
source .venv/bin/activate

# Or with pip
pip install -e .
```

## 2. Install SWE-bench Harness

```bash
git clone https://github.com/princeton-nlp/SWE-bench
pip install -e SWE-bench
```

## 3. Set API Keys

```bash
export FIREWORKS_API_KEY="your_api_key"
export ELASTICSEARCH_URL="https://..."
export ELASTICSEARCH_API_KEY="..."
export ELASTICSEARCH_INDEX_NAME="eval-protocol"
```

## 4. Run Locally

**Terminal 1:**
```bash
python server.py
```

**Terminal 2:**
```bash
pytest test_swebench.py -v -s
```

## 5. View Results

Open http://localhost:8000 in your browser to see:
- Live progress
- Resolved/unresolved instances
- Agent trajectories
- Cost tracking

## Testing Different Models

Edit `test_swebench.py` line ~42:
```python
completion_params=[{
    "model": "accounts/fireworks/models/your-model",
}],
```

## Testing More Instances

Edit `test_swebench.py` line ~26:
```python
return create_rows_from_indices(10)  # Change from 2 to 10
```

That's it! You're ready to evaluate models on SWE-bench.






