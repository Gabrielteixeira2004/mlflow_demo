import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def main():
    # 1. Prepare Data (as Pandas DataFrame this time)
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Prepare validation data for MLflow Evaluate
    # It requires the features and the label in one DataFrame
    eval_data = X_test.copy()
    eval_data["target"] = y_test

    configs = [
        {"n_estimators": 1, "max_depth": 2},
        {"n_estimators": 5, "max_depth": 4},
    ]

    mlflow.set_experiment("Iris_With_Evaluation_Tables")

    for i, params in enumerate(configs):
        with mlflow.start_run(run_name=f"RF_Eval_{i}") as run:
            
            # Log Params
            mlflow.log_params(params)

            # Train
            model = RandomForestClassifier(**params, random_state=42)
            model.fit(X_train, y_train)

            # 1. Log the model FIRST
            model_info = mlflow.sklearn.log_model(model, name="model")

            # 2. Run MLflow Evaluate
            # This calculates metrics AND creates the "Evaluation Table"
            print(f"Evaluating model: {run.info.run_name}...")
            
            mlflow.models.evaluate(
                model=model_info.model_uri,
                data=eval_data,
                targets="target",
                model_type="classifier"
            )
            
            print("  -> Evaluation complete (Confusion Matrix & Tables logged)")

if __name__ == "__main__":
    main()