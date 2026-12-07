"""Run the reproducible pipeline: python workflows/prefect_flow.py"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

try:
    from prefect import flow, task
except ImportError:
    raise SystemExit("Install prefect first: pip install prefect")

@task
def generate():
    subprocess.run([sys.executable, str(ROOT/"src/generate_data.py")], check=True)

@task
def train_and_evaluate():
    subprocess.run([sys.executable, str(ROOT/"src/train.py")],
                   cwd=ROOT/"src", check=True)

@flow(name="ev-charging-mlops")
def ev_charging_pipeline():
    generate()
    train_and_evaluate()

if __name__ == "__main__":
    ev_charging_pipeline()
