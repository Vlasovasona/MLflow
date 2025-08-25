import sys
import argparse
import mlflow
import warnings
import pandas as pd
import tempfile
import os
from sklearn.model_selection import train_test_split
from sklearn import datasets
from loguru import logger

# настройка логирования
logger.remove()
logger.add(sys.stdout, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")
warnings.filterwarnings('ignore')


def get_cancer_df():
    cancer = datasets.load_breast_cancer()
    X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y = pd.Series(cancer.target)
    logger.info('Cancer data downloaded')
    return X, y


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-size", default=0.33, type=float)
    args = parser.parse_args()
    TEST_SIZE = args.test_size

    logger.info(f'Data preprocessing started with test size: {TEST_SIZE}')

    # получаем данные
    X, y = get_cancer_df()

    # добавляем дополнительные признаки
    X['additional_feature'] = X['mean symmetry'] / X['mean texture']
    logger.info('Additional features added')

    # создаем временную директорию для сохранения файлов
    with tempfile.TemporaryDirectory() as tmpdir:
        datasets_dir = os.path.join(tmpdir, 'datasets')
        os.makedirs(datasets_dir, exist_ok=True)

        # сохраняем train
        train = X.iloc[:int(len(X)*(1 - TEST_SIZE))].copy()
        train['target'] = y.iloc[:int(len(y)*(1 - TEST_SIZE))]
        train_path = os.path.join(datasets_dir, 'train.csv')
        train.to_csv(train_path, index=False)
        mlflow.log_artifact(train_path, artifact_path='datasets')

        # сохраняем test
        test = X.iloc[int(len(X)*(1 - TEST_SIZE)):].copy()
        test['target'] = y.iloc[int(len(y)*(1 - TEST_SIZE)):]
        test_path = os.path.join(datasets_dir, 'test.csv')
        test.to_csv(test_path, index=False)
        mlflow.log_artifact(test_path, artifact_path='datasets')

        # логирование метрик
        mlflow.log_metric('full_data_size', len(X))
        mlflow.log_metric('features_count', X.shape[1])
        mlflow.log_metric('train_size', len(train))
        mlflow.log_metric('test_size', len(test))

    logger.info('Data preprocessing finished')