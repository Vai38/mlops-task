import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
import yaml


def setup_logger(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def write_metrics(output_path: str, payload: dict):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_config(config_path: str, logger: logging.Logger) -> dict:
    logger.info(f"Loading config from: {config_path}")

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        raise ValueError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML format: {e}")

    required = ["seed", "window", "version"]
    for field in required:
        if field not in config:
            raise ValueError(f"Missing required config field: '{field}'")

    if not isinstance(config["seed"], int):
        raise ValueError("Config field 'seed' must be an integer.")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError("Config field 'window' must be a positive integer.")
    if not isinstance(config["version"], str):
        raise ValueError("Config field 'version' must be a string.")

    logger.info(
        f"Config loaded — seed={config['seed']}, "
        f"window={config['window']}, version={config['version']}"
    )
    return config


def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Loading dataset from: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        raise ValueError(f"Input file not found: {input_path}")
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df.empty:
        raise ValueError("Input CSV is empty.")

    if "close" not in df.columns:
        raise ValueError("Required column 'close' not found in dataset.")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


def run_pipeline(df: pd.DataFrame, config: dict, logger: logging.Logger) -> dict:
    seed = config["seed"]
    window = config["window"]
    version = config["version"]

    np.random.seed(seed)
    logger.info(f"Random seed set: {seed}")

    logger.info(f"Computing rolling mean with window={window}...")
    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    df_valid = df.dropna(subset=["rolling_mean"]).copy()
    logger.info(
        f"Rows after excluding NaN rolling mean (first {window - 1} rows): {len(df_valid)}"
    )

    logger.info("Generating binary signal (1 if close > rolling_mean, else 0)...")
    df_valid["signal"] = (df_valid["close"] > df_valid["rolling_mean"]).astype(int)

    rows_processed = len(df_valid)
    signal_rate = round(float(df_valid["signal"].mean()), 4)

    logger.info(f"Rows processed : {rows_processed}")
    logger.info(f"Signal rate    : {signal_rate}")

    return {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "seed": seed,
        "status": "success"
    }


def main():
    parser = argparse.ArgumentParser(description="MLOps Batch Job")
    parser.add_argument("--input",    required=True, help="Path to input CSV")
    parser.add_argument("--config",   required=True, help="Path to config YAML")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    logger = setup_logger(args.log_file)
    logger.info("=" * 50)
    logger.info("Job started")
    logger.info("=" * 50)

    start_time = time.time()

    try:
        config = load_config(args.config, logger)
        df = load_data(args.input, logger)
        metrics = run_pipeline(df, config, logger)

        latency_ms = int((time.time() - start_time) * 1000)
        metrics["latency_ms"] = latency_ms

        write_metrics(args.output, metrics)

        logger.info(f"Latency        : {latency_ms} ms")
        logger.info("Job completed successfully.")
        logger.info("=" * 50)

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        logger.error(f"Job failed: {e}")

        error_payload = {
            "version": "v1",
            "status": "error",
            "error_message": str(e)
        }
        write_metrics(args.output, error_payload)
        print(json.dumps(error_payload, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()