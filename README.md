# ML Task 7 – Hyperparameter Optimization & Computational Budgeting

This project applies hyperparameter optimization and computational-budgeting techniques to the **Wine Quality (WineQT)** dataset.

## Task Objectives

The main concepts covered in this task are:

- Hyperparameter search
- Search-space design
- Grid Search
- Randomized Search
- Bayesian optimization with Optuna
- Early stopping
- Computational budgeting
- Model evaluation using Accuracy and Macro F1

> **Note:** The notebook installs `tpot`, but the provided notebook does not actually run a TPOT search. Optuna is also set up by defining an objective function, but no completed Optuna study/result is shown in the notebook. The README therefore reports only the experiments and results that are actually present in the notebook.

## Dataset

The project uses `WineQT.csv`.

The dataset contains:

- **1,143 rows**
- **13 columns**
- 11 physicochemical input features
- `quality` as the target variable
- `Id` as an identifier column

### Features

- fixed acidity
- volatile acidity
- citric acid
- residual sugar
- chlorides
- free sulfur dioxide
- total sulfur dioxide
- density
- pH
- sulphates
- alcohol

Target:

- `quality`

The target contains wine-quality classes from **3 to 8**. The class distribution is imbalanced, with classes 5 and 6 being the most common.

## Data Quality Checks

The notebook checks:

- Dataset shape and preview
- Data types
- Missing values
- Duplicate rows
- Target-class distribution

Results from the notebook:

- No missing values were found.
- No duplicate rows were found.
- All 1,143 records contain complete values.

## Experiments

### 1. Baseline Model

A Random Forest classifier is used as a baseline classification model.

The baseline test results reported in the notebook are:

- Accuracy: **0.72**
- Macro F1: **0.35**
- Weighted F1: **0.69**

The classification report shows that the model performs much better on the common classes 5 and 6 than on the rare classes 3, 4, and 8.

### 2. Grid Search

Grid Search tests every combination in a predefined search space.

The notebook uses:

- `n_estimators`: 100, 200
- `max_depth`: None, 10, 20
- `min_samples_split`: 2, 5
- `max_features`: sqrt, log2
- 5-fold Stratified Cross Validation
- Accuracy as the optimization metric

Best parameters found:

```text
max_depth = None
max_features = sqrt
min_samples_split = 2
n_estimators = 200
```

Results:

- Best CV Accuracy: **0.6641**
- Test Accuracy: **0.7162**
- Test Macro F1: **0.3458**
- Runtime: **111.26 seconds**

### 3. Randomized Search

Randomized Search samples a limited number of parameter combinations instead of testing every possible combination.

Search space:

- `n_estimators`: 100, 150, 200, 300, 400
- `max_depth`: None, 10, 15, 20, 25
- `min_samples_split`: 2, 5, 10
- `min_samples_leaf`: 1, 2, 4
- `max_features`: sqrt, log2
- `class_weight`: None, balanced

Computational budget:

- `n_iter = 20`
- 5-fold cross validation
- Accuracy scoring

Best parameters:

```text
n_estimators = 200
min_samples_split = 5
min_samples_leaf = 2
max_features = log2
max_depth = None
class_weight = None
```

Results:

- Best CV Accuracy: **0.6608**
- Test Accuracy: **0.6987**
- Test Macro F1: **0.3391**
- Runtime: **57.21 seconds**

Randomized Search required considerably less time than Grid Search because it evaluated only 20 sampled configurations.

### 4. Optuna Bayesian Optimization

The notebook defines an Optuna objective function for optimizing a Random Forest.

The search space includes:

- `n_estimators`: 100–400
- `max_depth`: 5–30
- `min_samples_split`: 2–10
- `min_samples_leaf`: 1–5

The objective uses 5-fold cross-validation and returns mean validation accuracy.

The provided notebook defines the optimization objective, but it does **not** contain a completed `study.optimize()` run or a final Optuna result. Therefore, no Optuna performance result is claimed here.

### 5. Early Stopping

A `HistGradientBoostingClassifier` is trained with early stopping enabled.

Configuration:

- `max_iter = 300`
- `learning_rate = 0.08`
- `early_stopping = True`
- `validation_fraction = 0.15`
- `n_iter_no_change = 20`

Results:

- Test Accuracy: **0.6463**
- Test Macro F1: **0.3656**
- Training Time: **0.52 seconds**
- Iterations actually used: **41**

Early stopping reduced the number of boosting iterations from the maximum of 300 to 41.

## Computational Budgeting

Computational budgeting means limiting the amount of computation used during model optimization.

This project demonstrates budgeting through:

- A small Grid Search space
- `n_iter=20` for Randomized Search
- 5-fold cross-validation
- Timing each experiment
- Early stopping for gradient boosting

### Runtime Comparison

| Method | Test Accuracy | Macro F1 | Runtime |
|---|---:|---:|---:|
| Baseline Random Forest | 0.7200 | 0.3500 | — |
| Grid Search | 0.7162 | 0.3458 | 111.26 s |
| Randomized Search | 0.6987 | 0.3391 | 57.21 s |
| Early Stopping | 0.6463 | 0.3656 | 0.52 s |

The baseline achieved the highest reported accuracy, while the early-stopping model achieved the highest reported Macro F1 among the listed tuned experiments.

## Technologies Used

- Python
- pandas
- NumPy
- Matplotlib
- scikit-learn
- Optuna
- TPOT package installation

## Installation

Create a virtual environment if desired, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Notebook

1. Put `WineQT.csv` in the same directory as the notebook.
2. Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab.
3. Install the required packages.
4. Run the cells from top to bottom.

## Project Structure

```text
ML-Task-7/
│
├── WineQT.csv
├── ML_Task_7.ipynb
├── README.md
└── requirements.txt
```

## Key Learning Outcomes

After completing this task, you should understand:

1. How to define a hyperparameter search space.
2. The difference between exhaustive Grid Search and sampled Randomized Search.
3. How Bayesian optimization can be prepared using Optuna.
4. How computational budgets control optimization cost.
5. How early stopping can reduce unnecessary training.
6. Why Accuracy alone may not be sufficient for imbalanced multiclass classification.
7. How to compare models using both performance and computational cost.

## Author

**ML Task 7 – Hyperparameter Optimization**
