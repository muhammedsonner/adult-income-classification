from src.data import load_dataset, split_features_target, split_train_test
from src.evaluate import evaluate_models, save_metrics, select_best_model_name
from src.preprocessing import build_preprocessor
from src.train import build_models, save_model, train_models


def main() -> None:
    df = load_dataset()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    preprocessor = build_preprocessor()
    models = build_models()
    trained_pipelines = train_models(models, preprocessor, X_train, y_train)

    results_df = evaluate_models(trained_pipelines, X_test, y_test)
    metrics_path = save_metrics(results_df)

    best_name = select_best_model_name(results_df)
    best_pipeline = trained_pipelines[best_name]
    model_path = save_model(best_pipeline)

    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
