import pandas as pd

from ml.schema import MODEL_FEATURES


def get_available_features(df: pd.DataFrame) -> list[str]:
    return [col for col in MODEL_FEATURES if col in df.columns]


def build_model_input(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in MODEL_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(
            "Faltan variables requeridas por el modelo: " + ", ".join(missing)
        )

    return df.loc[:, MODEL_FEATURES].copy()


def predict_dataframe(model, df: pd.DataFrame):
    if model is None:
        return None

    x = build_model_input(df)
    if x.empty:
        return None

    if x.isna().any().any():
        missing_values = x.columns[x.isna().any()].tolist()
        raise ValueError(
            "Hay valores nulos en variables del modelo: " + ", ".join(missing_values)
        )

    return model.predict(x)
