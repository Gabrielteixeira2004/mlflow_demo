# MLflow Demo Project

This project demonstrates a simple MLflow workflow using scikit-learn's Random Forest Classifier on the Iris dataset. It showcases experiment tracking, model logging, and model evaluation using MLflow.

## Prerequisites

- **uv**: This project uses `uv` for fast Python package management. Ensure you have it installed:
  ```bash
  # on macOS/Linux
  curl -LsSf https://astral.sh/uv/install.sh | sh

  # on Windows
  powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

## Setup

1. **Clone the repository** (if applicable) or navigate to the project directory.

2. **Sync dependencies**:
   Install the required Python environment and packages defined in `pyproject.toml` and `uv.lock`.
   ```bash
   uv sync
   ```

## Usage

### Run the Experiment

Execute the training script. This script will:
1. Load the Iris dataset.
2. Train multiple Random Forest models with different hyperparameters.
3. Log parameters, metrics, and models to MLflow.
4. Perform partial model evaluation.

```bash
uv run main.py
```

### View MLflow UI

To visualize the experiments, runs, and artifacts:

```bash
uv run mlflow ui
```

Then open your browser at [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Project Structure

- **`main.py`**: The main entry point. It sets up the MLflow experiment, runs trials, and logs results.
- **`pyproject.toml` / `uv.lock`**: Project dependencies managed by `uv`.
- **`mlruns/`**: Local directory where MLflow stores run data (if no tracking URI is configured).
