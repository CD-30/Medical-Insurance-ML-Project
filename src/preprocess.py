import pandas as pd
import os
import yaml
from src.utils import load_config
from src.logger import get_logger
from src.data_load import data_load
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.preprocessing import PowerTransformer, StandardScaler
import joblib



def preprocess_data():
    config = load_config()

    logger = get_logger(config['logging']['log_file'])
    processed_path = config['data']['processed_path']
    target_col = config['data']['target_column']
    preprocessor_path = config['artifacts']['preprocessor_path']

    try:
        df = data_load()
    except Exception as e:
        logger.error(f'Failed to read processed data: {e}')
        raise
    
    logger.info('Starting Data Preprocessing...')

    # Separate features and target
    x = df.drop(columns=[target_col])
    y = df[target_col]

    # Train-test split 
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    logger.info(f'Train shape: {x_train.shape}, Test shape: {x_test.shape}')


    strategy_1 = config['preprocessing']['miss_categorical_strategy_1']
    strategy_2 = config['preprocessing']['miss_categorical_strategy_2']
    fill_value_1 = config['preprocessing']['miss_cat_1_fill']
    fill_value_2 = config['preprocessing']['miss_cat_2_fill']


    numeric_pipeline = Pipeline([
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scale', StandardScaler())
    ])
    
    missing_cat_pipeline_1 = Pipeline([
        ('impute', SimpleImputer(strategy= strategy_1, fill_value= fill_value_1)),
        ('encode', OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore'))
    ])

    missing_cat_pipeline_2 = Pipeline([
        ('impute', SimpleImputer(strategy= strategy_2, fill_value= fill_value_2)),
        ('encode', OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore'))
    ])

    categorical_pipeline_1 = Pipeline([
        ('encode', OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore'))
    ])

    categorical_pipeline_2 = Pipeline([
        ('encode', OrdinalEncoder(categories=[["Never","Rarely","Occasionally","Frequently"]]))
    ])

    categorical_pipeline_3 = Pipeline([
        ('encode', OrdinalEncoder(categories=[["Basic","Standard","Premium"]]))
    ])


    num_cols = config['features']['numerical']
    miss_col_1 = config['features']['categorical']['miss_categorical_1']
    miss_col_2 = config['features']['categorical']['miss_categorical_2']
    cat_col_1 = config['features']['categorical']['ohe']
    cat_col_2 = config['features']['categorical']['ord_1']
    cat_col_3 = config['features']['categorical']['ord_2']


    preprocessor = ColumnTransformer(transformers = [
        ('num', numeric_pipeline, num_cols),
        ('miss_cat_1', missing_cat_pipeline_1, miss_col_1),
        ('miss_cat_2', missing_cat_pipeline_2, miss_col_2),
        ('ohe', categorical_pipeline_1, cat_col_1),
        ('ord_1', categorical_pipeline_2, cat_col_2),
        ('ord_2', categorical_pipeline_3, cat_col_3)
    ])


    x_train_processed = preprocessor.fit_transform(x_train)
    x_test_processed = preprocessor.transform(x_test)


    os.makedirs(os.path.dirname(preprocessor_path), exist_ok=True)
    joblib.dump(preprocessor, preprocessor_path)

    logger.info("Data Preprocessing completed Successfully")

    return (
        x_train_processed,
        x_test_processed,
        y_train.values,
        y_test.values,
        preprocessor_path
    )


if __name__ == '__main__':
    preprocess_data()

