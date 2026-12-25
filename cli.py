import argparse
import json
import sys

from src.config import config
from src.pipeline import run_pipeline
from src.predict import predict_single_row


def parse_args():
    parser = argparse.ArgumentParser(description="Auto ML pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train, tune, and save a model")
    train_parser.add_argument(
        "file_path", type=str, help="Path of the dataset (CSV or Excel)"
    )
    train_parser.add_argument(
        "--target", type=str, required=True, help="The target column"
    )
    train_parser.add_argument(
        "--problem", type=str, required=True, choices=config.PROBLEM_TYPES, help="regression or classification"
    )
    train_parser.add_argument(
        "--top-n", type=int, default=2, help="the best n models to be tuned"
    )
    train_parser.add_argument(
        "--iter-n", type=int, default=20, help="how many random hyperparameter combinations are tried for each tuned model"
    )
    train_parser.add_argument(
        "--models", nargs="+", default=None,
        help='models to train, e.g. --models "Random Forest" "Gradient Boosting" (default: all)'
    )

    predict_parser = subparsers.add_parser("predict", help="Predict a single row using a saved model")
    predict_parser.add_argument(
        "--row-json", type=str, required=True, help='JSON string of one record, e.g. \'{"f1": 1.2, "f2": "A"}\''
    )
    predict_parser.add_argument(
        "--model-dir", type=str, default=None, help="Path to models/v1_<timestamp> (defaults to latest)"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.command == "train":
        try:
            result = run_pipeline(
                args.file_path, args.target, args.problem, args.top_n, args.iter_n, args.models
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"Error: {e}")
            sys.exit(1)

        print("\nBest model:", result['best_model_name'])

        print("\nTest metrics:")
        for name, value in result['test_metrics'].items():
            print(f"  {name}: {value:.4f}")

        print("\nModel saved in:", result['model_dir'])
        print("\nAll models (validation):")
        print(result['results_df'])

    elif args.command == "predict":
        try:
            row_data = json.loads(args.row_json)
            result = predict_single_row(row_data, model_dir=args.model_dir)
        except (json.JSONDecodeError, FileNotFoundError, ValueError) as e:
            print(f"Error: {e}")
            sys.exit(1)

        print("\nPrediction:")
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()