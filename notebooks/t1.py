import yaml
import joblib
import pandas as pd
from src.logger import get_logger


def load_config():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)


def predict(input_df: pd.DataFrame):
    config = load_config()
    logger = get_logger(config["logging"]["log_file"])

    model_path = config["artifacts"]["model_path"]
    preprocessor_path = config["artifacts"]["preprocessor_path"]

    logger.info("Starting prediction")

    # Load artifacts
    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)

    # Preprocess input
    X_processed = preprocessor.transform(input_df)

    # Predict
    predictions = model.predict(X_processed)

    logger.info("Prediction completed")

    return predictions


if __name__ == "__main__":
    sample_input = pd.read_csv("data/raw_data/sample_input.csv")
    preds = predict(sample_input)
    print(preds)
