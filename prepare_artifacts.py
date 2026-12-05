import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_train.csv"
)
TEST_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_test.csv"
)

NUM_COLS = ["year", "km_driven", "mileage", "engine", "max_power"]
CAT_COLS = ["fuel", "seller_type", "transmission", "owner", "seats"]
FEATURE_COLS = NUM_COLS + CAT_COLS
MEDIAN_COLS = ["mileage", "engine", "max_power", "seats"]

PICKLE_OUTPUT_PATH = Path("car_price_model.pkl")
TEST_CSV_OUTPUT_PATH = Path("cars_test_50.csv")


def clean_numeric_units(df: pd.DataFrame) -> pd.DataFrame:
    """Извлекает числовые значения из строк с единицами измерения."""
    cleaned = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        cleaned[col] = (
            cleaned[col].astype(str).str.extract(r"(\d+\.?\d*)")[0].astype(float)
        )
    return cleaned


def apply_medians_and_types(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Заполняет пропуски переданными медианами и приводит engine и seats к int."""
    prepared = df.copy()
    for col, med_val in medians.items():
        if col in prepared.columns:
            prepared[col] = prepared[col].fillna(med_val)
    for int_col in ["engine", "seats"]:
        if int_col in prepared.columns:
            prepared[int_col] = prepared[int_col].astype(int)
    return prepared


def main() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # 1. Загрузка данных
    df_train = pd.read_csv(TRAIN_URL)
    df_test = pd.read_csv(TEST_URL)

    # 2. Удаление частичных дубликатов в train (без учёта целевой переменной)
    subset_no_target = df_train.columns.difference(["selling_price"])
    df_train = df_train.drop_duplicates(subset=subset_no_target).reset_index(drop=True)

    # 3. Очистка единиц измерения и удаление столбца torque
    df_train = clean_numeric_units(df_train).drop(columns=["torque"])
    df_test = clean_numeric_units(df_test).drop(columns=["torque"])

    # 4. Подсчёт медиан по train, заполнение пропусков и приведение типов
    medians = {col: float(df_train[col].median()) for col in MEDIAN_COLS}
    df_train = apply_medians_and_types(df_train, medians)
    df_test = apply_medians_and_types(df_test, medians)

    # 5. Сохранение 50 объектов из тестовой выборки (сырые признаки без name и selling_price)
    test_sample_50 = (
        df_test[FEATURE_COLS]
        .sample(n=50, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )
    test_sample_50.to_csv(TEST_CSV_OUTPUT_PATH, index=False)

    # 6. Признаки и целевая переменная
    y_train = df_train["selling_price"]
    X_train = df_train[FEATURE_COLS].copy()

    y_test = df_test["selling_price"]
    X_test = df_test[FEATURE_COLS].copy()

    # 7. Единый препроцессор (StandardScaler + OneHotEncoder) и Ridge через GridSearchCV
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CAT_COLS,
            ),
        ],
        remainder="drop",
    )

    pipe_ridge = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", Ridge(max_iter=100_000)),
        ]
    )

    ridge_params = {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100]}
    grid_search = GridSearchCV(
        estimator=pipe_ridge,
        param_grid=ridge_params,
        cv=10,
        scoring="r2",
    )
    grid_search.fit(X_train, y_train)

    best_pipeline = grid_search.best_estimator_
    fitted_prep = best_pipeline.named_steps["prep"]
    fitted_scaler = fitted_prep.named_transformers_["num"]
    fitted_ohe = fitted_prep.named_transformers_["cat"]
    fitted_model = best_pipeline.named_steps["model"]

    ohe_feature_names = list(fitted_ohe.get_feature_names_out(CAT_COLS))
    final_feature_names = NUM_COLS + ohe_feature_names

    # Проверка предсказаний на X_test и на cars_test_50.csv
    sample_50_preds = best_pipeline.predict(test_sample_50)

    artifacts = {
        "pipeline": best_pipeline,
        "preprocessor": fitted_prep,
        "scaler": fitted_scaler,
        "ohe": fitted_ohe,
        "model": fitted_model,
        "best_params": grid_search.best_params_,
        "best_cv_r2": float(grid_search.best_score_),
        "test_r2": float(best_pipeline.score(X_test, y_test)),
        "medians": medians,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "feature_cols": FEATURE_COLS,
        "ohe_feature_names": ohe_feature_names,
        "final_feature_names": final_feature_names,
        "scaler_mean": fitted_scaler.mean_.tolist(),
        "scaler_scale": fitted_scaler.scale_.tolist(),
        "scaler_var": fitted_scaler.var_.tolist(),
        "coefficients": fitted_model.coef_.tolist(),
        "intercept": float(fitted_model.intercept_),
        "train_numeric_summary": X_train[NUM_COLS].describe().to_dict(),
        "cat_categories": {
            col: cats.tolist() for col, cats in zip(CAT_COLS, fitted_ohe.categories_)
        },
    }

    with open(PICKLE_OUTPUT_PATH, "wb") as f_out:
        pickle.dump(artifacts, f_out)

    print(f"Сохранено: {PICKLE_OUTPUT_PATH.resolve()}")
    print(f"Сохранено: {TEST_CSV_OUTPUT_PATH.resolve()} (строк: {len(test_sample_50)})")
    print(f"Лучшие параметры: {grid_search.best_params_}")
    print(f"Test R2: {artifacts['test_r2']:.4f}")
    print(f"Первые 5 предсказаний на test_sample_50: {np.round(sample_50_preds[:5], 2)}")


if __name__ == "__main__":
    main()