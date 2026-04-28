import yaml
from src.utils import load_config
from src.logger import get_logger
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from src.preprocess import preprocess_data
import mlflow
import mlflow.sklearn




def train_model():
    config = load_config()
    logger = get_logger(config["logging"]["log_file"])

    logger.info('Starting model training...')

    # Get processed data 
    (x_train_processed, x_test_processed, y_train, y_test, preprocessor_path) = preprocess_data()

    # MLflow setup 
    mlflow.set_experiment('Medical Insurance')

    model_1 = LinearRegression()
    model_2 = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        warm_start=True
    )

    models = {
        'LinearRegression': model_1,
        'RandomForest': model_2
    }


    # SAFETY: close any active run
    if mlflow.active_run():
        mlflow.end_run()

    for model_name, model in models.items():
        
        with mlflow.start_run(run_name=model_name):
            # -------- Model --------
        
            logger.info(f'Training {model_name}')

            model.fit(x_train_processed, y_train)

            # -------- Predictions --------
            y_pred = model.predict(x_test_processed)

            # -------- Evaluation metrics --------
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = root_mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            mape = mean_absolute_percentage_error(y_test, y_pred)

            mlflow.log_param('model_name', model_name)

            # -------- Log metrics --------
            mlflow.log_metric('r2_score', r2)
            mlflow.log_metric('mean_square_error', mse)
            mlflow.log_metric('root_mean_square_error', rmse)
            mlflow.log_metric('mean_absolute_error', mae)
            mlflow.log_metric('mean_absolute_percentage_error', mape)


            # -------- Log artifacts --------
            mlflow.log_artifact(preprocessor_path)
            mlflow.sklearn.log_model(model, artifact_path="models")

            logger.info(f'{model_name} run completed')


    logger.info("Model training completed Successfully")

    return model


if __name__ == "__main__":
    train_model()

