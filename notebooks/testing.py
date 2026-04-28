import yaml
from src.logger import get_logger
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from src.preprocess import preprocess_data
import mlflow
import mlflow.sklearn



def load_config():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)


def train_model():
    config = load_config()
    logger = get_logger(config["logging"]["log_file"])

    logger.info('Starting model training...')

    # -------- Get processed data --------
    (x_train_processed, x_test_processed, y_train, y_test, preprocessor_path) = preprocess_data()

    # -------- MLflow setup --------
    mlflow.set_experiment('Medical Insurance')

    with mlflow.start_run():
        # -------- Model --------
        model = LinearRegression()
        model.fit(x_train_processed, y_train)

        # -------- Predictions --------
        y_pred = model.predict(x_test_processed)

        # -------- Evaluation metrics --------
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)

        # -------- Log metrics --------
        mlflow.log_metric('r2_score', r2)
        mlflow.log_metric('mean_square_error', mse)
        mlflow.log_metric('root_mean_square_error', rmse)
        mlflow.log_metric('mean_absolute_error', mae)
        mlflow.log_metric('mean_absolute_percentage_error', mape)


        # -------- Log artifacts --------
        mlflow.log_artifact(preprocessor_path)
        mlflow.sklearn.log_model(model, artifact_path="models")

        logger.info("Model training completed Successfully")

    return model


if __name__ == "__main__":
    train_model()

