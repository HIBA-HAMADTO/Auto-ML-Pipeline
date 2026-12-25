# AutoML Pipeline

A small AutoML tool for tabular data. You give it a CSV or Excel file, pick the target column and say whether the problem is **regression** or **classification**. It then loads and checks the data, preprocesses it, trains a set of models, tunes the best ones, tests the winner once on unseen data and saves it, ready to reuse.

You can run it from the **command line** or from a **Streamlit** web page. Every run is tracked with **MLflow**.

## How it works

1. **Load and validate**: reads a CSV/Excel file and checks that the target column suits the chosen problem type.
2. **Split**: 64% train, 16% validation, 20% test.
3. **Preprocess**: handles missing values, clips outliers with the IQR method, scales numeric features and encodes categorical ones. It is fitted on the training set only, to avoid leakage.
4. **Train**: trains every selected model and compares them on the validation set with cross-validation.
5. **Tune**: runs a randomized hyperparameter search (`RandomizedSearchCV`) on the top N models that have a search grid.
6. **Compare**: shows each tuned model against its untuned version on the validation set and picks the best one.
7. **Test**: evaluates the final model once on the test set.
8. **Save**: stores the model, the preprocessor, a model card and a requirements file in a versioned folder.

### Models

| Regression | Classification |
|---|---|
| Linear Regression | Logistic Regression |
| Ridge | Decision Tree |
| Lasso | Random Forest |
| ElasticNet | Gradient Boosting |
| Random Forest | AdaBoost |
| Gradient Boosting | K-Nearest Neighbors |
| Support Vector Regression | Support Vector Machine |
| Voting Ensemble | Voting Ensemble |

Tuning grids exist for every model except the SVMs.

### Metrics

- **Regression:** R², RMSE, MAE
- **Classification:** accuracy, precision, recall, F1, ROC-AUC (binary targets only)

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12 (see `.python-version`).

```bash
git clone <your repository link>
cd Auto-ML-Pipeline
uv sync
source .venv/bin/activate
```

## Usage

### Command line

```bash
python cli.py <file_path> --target <column> --problem <regression|classification> [options]
```

| Argument | Description | Default |
|---|---|---|
| `file_path` | Path of the dataset (CSV or Excel) | required |
| `--target` | Name of the target column | required |
| `--problem` | `regression` or `classification` | required |
| `--top-n` | How many of the best models to tune | 2 |
| `--iter-n` | Random hyperparameter combinations tried per tuned model | 20 |
| `--models` | Names of the models to train (use quotes) | all models |

Examples:

```bash
# Train all models, tune the best 2
python cli.py data/gas_turbine_data.csv --target NOX --problem regression

# Quick test: train only two models, tune one with 3 tries
python cli.py data/breast_cancer.csv --target target --problem classification \
  --top-n 1 --iter-n 3 --models "Logistic Regression" "Decision Tree"
```

When it finishes, the CLI prints the best model, its test metrics, the folder where the model was saved and the validation table of all models.

### Streamlit

```bash
streamlit run app.py
```

1. Upload a CSV or Excel file and look at the preview.
2. Choose the target column and the problem type.
3. Optionally tick **Show EDA** to see the data summary, data types, missing values, distributions, a correlation heatmap and, for classification, the target distribution.
4. Choose which models to train, how many to tune and how many random tries each gets.
5. Press **Run pipeline**. The results show the best model, the test metrics, the tuned vs. untuned comparison, the validation table and charts of all models, and a download button for the best model.

Large datasets and many tuning tries can take a long time. For a quick check, use few models, `--top-n 1` and `--iter-n 3`.

### Using a saved model

Every run creates a folder `models/v1_<timestamp>/` containing:

| File | Content |
|---|---|
| `best_model.pkl` | the final trained model |
| `preprocessor.pkl` | the fitted preprocessing pipeline |
| `model_card.json` | scores, data info, feature names, hyperparameters |
| `requirements.json` | the package requirements for deployment |

```python
import joblib
import pandas as pd

model = joblib.load("models/v1_<timestamp>/best_model.pkl")
preprocessor = joblib.load("models/v1_<timestamp>/preprocessor.pkl")

new_data = pd.read_csv("new_data.csv")   # same feature columns as the training data, without the target
predictions = model.predict(preprocessor.transform(new_data))
```

Run it from the project root, because the saved preprocessor refers to classes in `src/`.

## Project structure

```
Auto-ML-Pipeline/
├── app.py              # Streamlit interface
├── cli.py              # command-line interface
├── pyproject.toml      # dependencies (uv)
├── uv.lock             # locked package versions
├── data/               # datasets (not committed)
├── models/             # saved model packages (not committed)
├── experiments/        # MLflow runs (not committed)
└── src/
    ├── config.py       # settings: random state, CV folds, paths, problem types
    ├── data_handle.py  # loads CSV / Excel files
    ├── target.py       # validates and separates the target column
    ├── eda.py          # exploratory data analysis tables and plots
    ├── outlier.py      # IQR outlier handler
    ├── prep.py         # train/validation/test split and preprocessing pipeline
    ├── models.py       # the model dictionaries (get_models)
    ├── train.py        # training, evaluation and comparison of all models
    ├── tracking.py     # MLflow setup
    ├── tuning.py       # search grids, randomized search, tuned vs. untuned comparison
    ├── evaluation.py   # final test-set evaluation
    ├── save.py         # versioned model package, model card, requirements
    └── pipeline.py     # run_pipeline: connects all the steps
```

`cli.py` and `app.py` contain no machine-learning logic. They only collect the user's choices and call `run_pipeline` in `src/pipeline.py`, so both interfaces behave the same way.

## Libraries

| Library | Used for |
|---|---|
| pandas, numpy | data handling and calculations |
| openpyxl | reading Excel files |
| scikit-learn | preprocessing, models, cross-validation, randomized search, metrics |
| matplotlib, seaborn | EDA and comparison plots |
| MLflow | tracking experiments, parameters, metrics and tuned models |
| joblib | saving and loading the model and preprocessor |
| streamlit | the web interface |
| argparse (standard library) | the command-line interface |

## Notes and limitations

- Classification metrics work for **binary** targets, and the target must be numeric (for example 0/1).
- The test set is used only once, for the final model, never for choosing or tuning models.
- Preprocessing is fitted on the training data only.