# MLOps Batch Job — MetaStackerBandit T0 Assessment

A minimal MLOps-style batch pipeline that loads OHLCV data, computes a rolling mean signal, and outputs structured metrics with full logging.

---

## Local Run

```bash
pip install -r requirements.txt

python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

---

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.499,
  "seed": 42,
  "status": "success",
  "latency_ms": 130
}
```

---

## Config Fields

| Field   | Type   | Description                     |
|---------|--------|---------------------------------|
| seed    | int    | Random seed for reproducibility |
| window  | int    | Rolling mean window size        |
| version | string | Pipeline version tag            |