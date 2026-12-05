import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

DEFAULT_PICKLE_PATH = Path("car_price_model.pkl")
DEFAULT_SAMPLE_CSV_PATH = Path("cars_test_50.csv")
TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_train.csv"
)

st.set_page_config(
    page_title="Car Price Prediction — Ridge Regression",
    layout="wide",
)


def clean_numeric_units(df: pd.DataFrame) -> pd.DataFrame:
    """Извлекает числовые значения из столбцов с единицами измерения."""
    cleaned = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        if col in cleaned.columns:
            cleaned[col] = (
                cleaned[col]
                .astype(str)
                .str.extract(r"(\d+\.?\d*)")[0]
                .astype(float)
            )
    return cleaned


def prepare_features_for_inference(
    df: pd.DataFrame,
    artifacts: dict,
) -> pd.DataFrame:
    """Приводит входной датафрейм к формату, ожидаемому пайплайном."""
    prepared = clean_numeric_units(df)
    medians = artifacts.get("medians", {})
    feature_cols = artifacts["feature_cols"]

    for col, med_val in medians.items():
        if col in prepared.columns:
            prepared[col] = pd.to_numeric(prepared[col], errors="coerce").fillna(med_val)

    for num_col in artifacts["num_cols"]:
        if num_col in prepared.columns and num_col not in medians:
            prepared[num_col] = pd.to_numeric(prepared[num_col], errors="coerce")

    for int_col in ["engine", "seats"]:
        if int_col in prepared.columns:
            prepared[int_col] = prepared[int_col].round().astype(int)

    missing_cols = [col for col in feature_cols if col not in prepared.columns]
    if missing_cols:
        raise ValueError(f"В загруженном файле отсутствуют столбцы: {missing_cols}")

    return prepared[feature_cols].copy()


@st.cache_resource
def load_artifacts(pickle_path: str) -> dict:
    """Загружает модель, скейлер, энкодер и метаданные из .pickle-файла."""
    path = Path(pickle_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Файл '{pickle_path}' не найден."
        )
    with open(path, "rb") as f_in:
        return pickle.load(f_in)


@st.cache_data
def load_eda_dataframe() -> tuple[pd.DataFrame, str]:
    """Загружает предобработанный тренировочный датасет для визуализаций EDA."""
    try:
        df_raw = pd.read_csv(TRAIN_URL)
        subset_no_target = df_raw.columns.difference(["selling_price"])
        df_clean = df_raw.drop_duplicates(subset=subset_no_target).reset_index(drop=True)
        df_clean = clean_numeric_units(df_clean).drop(columns=["torque"], errors="ignore")
        for col in ["mileage", "engine", "max_power", "seats"]:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        for int_col in ["engine", "seats"]:
            if int_col in df_clean.columns:
                df_clean[int_col] = df_clean[int_col].astype(int)
        return df_clean, "train_clean"
    except Exception:
        if DEFAULT_SAMPLE_CSV_PATH.exists():
            df_sample = pd.read_csv(DEFAULT_SAMPLE_CSV_PATH)
            return prepare_features_for_inference_raw(df_sample), "cars_test_50"
        raise


def prepare_features_for_inference_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Вспомогательная очистка при fallback-загрузке локального CSV."""
    cleaned = clean_numeric_units(df)
    for col in ["mileage", "engine", "max_power", "seats"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(
                pd.to_numeric(cleaned[col], errors="coerce").median()
            )
    for int_col in ["engine", "seats"]:
        if int_col in cleaned.columns:
            cleaned[int_col] = cleaned[int_col].round().astype(int)
    return cleaned


def plot_histogram(series: pd.Series, title: str, xlabel: str, bins: int = 30) -> None:
    """Строит отдельную гистограмму распределения признака."""
    fig = plt.figure(figsize=(8, 4.5))
    plt.hist(series.dropna(), bins=bins, edgecolor="white", alpha=0.85)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Количество объектов")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_top_coefficients(
    feature_names: list[str],
    coefficients: list[float],
    top_n: int = 15,
) -> None:
    """Строит горизонтальную столбчатую диаграмму топ-N весов модели."""
    coef_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "abs_coef": np.abs(coefficients),
        }
    ).sort_values("abs_coef", ascending=False)

    top_df = coef_df.head(top_n).iloc[::-1]
    colors = ["#2b8cbe" if val >= 0 else "#d95f02" for val in top_df["coefficient"]]

    fig = plt.figure(figsize=(9, max(4.5, 0.38 * len(top_df))))
    plt.barh(top_df["feature"], top_df["coefficient"], color=colors)
    plt.axvline(0.0, color="black", linewidth=0.9)
    plt.title(f"Топ-{len(top_df)} признаков по модулю коэффициента Ridge")
    plt.xlabel("Значение коэффициента (для стандартизованных числовых признаков — на 1 std)")
    plt.ylabel("Признак")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.title("Оценка стоимости автомобилей (Ridge + OHE + StandardScaler)")
    st.caption("ДЗ-1-base")

    try:
        artifacts = load_artifacts(str(DEFAULT_PICKLE_PATH))
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    tab_eda, tab_predict, tab_weights = st.tabs(
        [
            "EDA и распределения",
            "Предсказание цены",
            "Веса модели",
        ]
    )

    # -------------------------------------------------------------------------
    # 1. Вкладка EDA
    # -------------------------------------------------------------------------
    with tab_eda:
        st.subheader("Исследовательский анализ данных (EDA)")
        try:
            df_eda, source_type = load_eda_dataframe()
        except Exception as exc:
            st.warning(f"Не удалось загрузить данные для EDA: {exc}")
            df_eda, source_type = None, "none"

        if df_eda is not None:
            st.write(
                f"Источник данных: `{source_type}` | Размер выборки: "
                f"**{df_eda.shape[0]}** строк × **{df_eda.shape[1]}** столбцов."
            )

            num_cols = [c for c in artifacts["num_cols"] if c in df_eda.columns]
            if "selling_price" in df_eda.columns:
                st.markdown("#### Распределение целевой переменной (`selling_price`)")
                plot_histogram(
                    df_eda["selling_price"],
                    title="Распределение цены продажи (selling_price)",
                    xlabel="Цена продажи",
                    bins=40,
                )

            st.markdown("#### Гистограммы числовых признаков")
            selected_num = st.selectbox(
                "Выберите числовой признак для гистограммы:",
                options=num_cols,
                index=num_cols.index("max_power") if "max_power" in num_cols else 0,
            )
            bins_count = st.slider("Число корзин (bins):", min_value=10, max_value=80, value=30)
            plot_histogram(
                df_eda[selected_num],
                title=f"Распределение признака {selected_num}",
                xlabel=selected_num,
                bins=bins_count,
            )

            cat_cols = [c for c in artifacts["cat_cols"] if c in df_eda.columns]
            if cat_cols:
                st.markdown("#### Распределение категориальных признаков")
                selected_cat = st.selectbox(
                    "Выберите категориальный признак:",
                    options=cat_cols,
                )
                vc = df_eda[selected_cat].astype(str).value_counts()
                fig_cat = plt.figure(figsize=(8, 4))
                plt.bar(vc.index, vc.values, alpha=0.85)
                plt.title(f"Частоты категорий: {selected_cat}")
                plt.xlabel(selected_cat)
                plt.ylabel("Количество объектов")
                plt.xticks(rotation=25)
                plt.grid(axis="y", alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_cat)
                plt.close(fig_cat)

            with st.expander("Сводная статистика числовых признаков"):
                st.dataframe(df_eda[num_cols].describe().round(2), width='stretch')

    # -------------------------------------------------------------------------
    # 2. Вкладка Предсказания (CSV или ручной ввод)
    # -------------------------------------------------------------------------
    with tab_predict:
        st.subheader("Применение обученной модели к новым объектам")
        input_mode = st.radio(
            "Выберите способ ввода признаков:",
            options=["Загрузить CSV-файл", "Ввести один объект вручную"],
            horizontal=True,
        )

        pipeline = artifacts["pipeline"]
        medians = artifacts.get("medians", {})
        cat_categories = artifacts.get("cat_categories", {})
        num_summary = artifacts.get("train_numeric_summary", {})

        if input_mode == "Загрузить CSV-файл":
            uploaded_file = st.file_uploader(
                "Загрузите CSV-файл с признаками автомобилей (например, `cars_test_50.csv`)",
                type=["csv"],
            )

            use_default_sample = False
            if uploaded_file is None and DEFAULT_SAMPLE_CSV_PATH.exists():
                use_default_sample = st.checkbox(
                    f"Использовать локальный тестовый файл `{DEFAULT_SAMPLE_CSV_PATH}`",
                    value=True,
                )

            df_input = None
            if uploaded_file is not None:
                df_input = pd.read_csv(uploaded_file)
            elif use_default_sample:
                df_input = pd.read_csv(DEFAULT_SAMPLE_CSV_PATH)

            if df_input is not None:
                st.write("Предпросмотр входных данных (первые 5 строк):")
                st.dataframe(df_input.head(5), width='stretch')

                if st.button("Рассчитать предсказания для CSV", type="primary"):
                    try:
                        X_ready = prepare_features_for_inference(df_input, artifacts)
                        preds = pipeline.predict(X_ready)

                        result_df = df_input.copy()
                        result_df["predicted_selling_price"] = np.round(preds, 2)

                        st.success(f"Готово! Рассчитано предсказаний: {len(result_df)}.")
                        st.dataframe(result_df, width='stretch')

                        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="Скачать результаты в CSV",
                            data=csv_bytes,
                            file_name="predictions.csv",
                            mime="text/csv",
                        )
                    except Exception as exc:
                        st.error(f"Ошибка при выполнении инференса: {exc}")

        else:
            st.markdown("Заполните характеристики автомобиля:")
            col_left, col_right = st.columns(2)

            def get_default_num(col_name: str, fallback: float) -> float:
                if col_name in medians:
                    return float(medians[col_name])
                if col_name in num_summary and "50%" in num_summary[col_name]:
                    return float(num_summary[col_name]["50%"])
                return fallback

            with col_left:
                year_val = st.number_input(
                    "Год выпуска (`year`)",
                    min_value=1980,
                    max_value=2026,
                    value=int(round(get_default_num("year", 2014.0))),
                    step=1,
                )
                km_driven_val = st.number_input(
                    "Пробег, км (`km_driven`)",
                    min_value=0,
                    max_value=5_000_000,
                    value=int(round(get_default_num("km_driven", 60000.0))),
                    step=1000,
                )
                mileage_val = st.number_input(
                    "Расход / пробег на единицу топлива (`mileage`)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(round(get_default_num("mileage", 19.3), 2)),
                    step=0.1,
                )
                engine_val = st.number_input(
                    "Объём двигателя, CC (`engine`)",
                    min_value=500,
                    max_value=6000,
                    value=int(round(get_default_num("engine", 1248.0))),
                    step=10,
                )
                max_power_val = st.number_input(
                    "Максимальная мощность, bhp (`max_power`)",
                    min_value=10.0,
                    max_value=600.0,
                    value=float(round(get_default_num("max_power", 82.0), 1)),
                    step=1.0,
                )

            with col_right:
                fuel_options = cat_categories.get(
                    "fuel", ["Diesel", "Petrol", "CNG", "LPG"]
                )
                seller_options = cat_categories.get(
                    "seller_type", ["Individual", "Dealer", "Trustmark Dealer"]
                )
                trans_options = cat_categories.get(
                    "transmission", ["Manual", "Automatic"]
                )
                owner_options = cat_categories.get(
                    "owner",
                    [
                        "First Owner",
                        "Second Owner",
                        "Third Owner",
                        "Fourth & Above Owner",
                        "Test Drive Car",
                    ],
                )
                seats_options = cat_categories.get("seats", [5, 4, 7, 8, 6, 9, 2, 10, 14])
                default_seat = int(round(get_default_num("seats", 5.0)))
                seat_idx = seats_options.index(default_seat) if default_seat in seats_options else 0

                fuel_val = st.selectbox("Тип топлива (`fuel`)", options=fuel_options)
                seller_val = st.selectbox("Тип продавца (`seller_type`)", options=seller_options)
                trans_val = st.selectbox(
                    "Коробка передач (`transmission`)", options=trans_options
                )
                owner_val = st.selectbox("Владелец (`owner`)", options=owner_options)
                seats_val = st.selectbox(
                    "Количество мест (`seats`)",
                    options=seats_options,
                    index=seat_idx,
                )

            if st.button("Предсказать стоимость", type="primary"):
                single_row = pd.DataFrame(
                    [
                        {
                            "year": year_val,
                            "km_driven": km_driven_val,
                            "mileage": mileage_val,
                            "engine": int(engine_val),
                            "max_power": max_power_val,
                            "fuel": fuel_val,
                            "seller_type": seller_val,
                            "transmission": trans_val,
                            "owner": owner_val,
                            "seats": int(seats_val),
                        }
                    ]
                )
                try:
                    X_single = prepare_features_for_inference(single_row, artifacts)
                    pred_price = float(pipeline.predict(X_single)[0])
                    st.success(f"Прогнозируемая стоимость автомобиля: **{pred_price:,.2f}**")
                except Exception as exc:
                    st.error(f"Ошибка при предсказании: {exc}")

    # -------------------------------------------------------------------------
    # 3. Вкладка Веса модели
    # -------------------------------------------------------------------------
    with tab_weights:
        st.subheader("Веса (коэффициенты) обученной модели Ridge")
        feature_names = artifacts.get("final_feature_names")
        coefficients = artifacts.get("coefficients")
        intercept = artifacts.get("intercept")

        if feature_names is None and "model" in artifacts:
            fitted_model = artifacts["model"]
            coefficients = fitted_model.coef_.tolist()
            intercept = float(fitted_model.intercept_)
            feature_names = [f"feature_{i}" for i in range(len(coefficients))]

        if coefficients is not None and feature_names is not None:
            if intercept is not None:
                st.write(f"Свободный коэффициент (`intercept`): **{intercept:,.2f}**")

            max_show = min(len(feature_names), 40)
            top_n = st.slider(
                "Сколько признаков отобразить на графике (по модулю веса):",
                min_value=5,
                max_value=max_show,
                value=min(15, max_show),
            )
            plot_top_coefficients(feature_names, coefficients, top_n=top_n)

            coef_table = pd.DataFrame(
                {
                    "feature": feature_names,
                    "coefficient": coefficients,
                    "abs_coefficient": np.abs(coefficients),
                }
            ).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

            st.markdown("#### Таблица всех коэффициентов")
            st.dataframe(coef_table.round(2), width='stretch')
        else:
            st.warning("В `.pickle`-файле не найдены коэффициенты модели.")


if __name__ == "__main__":
    main()