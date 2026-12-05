"""项目路径与实验配置。"""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = ROOT_DIR / "models"
TRAIN_PATH = DATA_DIR / "car_train.csv"
TEST_PATH = DATA_DIR / "car_testA.csv"
SAMPLE_PATH = DATA_DIR / "car_sample.csv"
RANDOM_STATE = 42
TARGET = "price"
ID_COLUMN = "SaleID"


def prepare_directories():
    """创建项目运行所需的输出目录。"""
    for directory in (OUTPUT_DIR, FIGURE_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
