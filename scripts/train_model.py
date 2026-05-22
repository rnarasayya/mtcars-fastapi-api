import logging
import pathlib

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = pathlib.Path(__file__).parent.parent
DATA_PATH = REPO_ROOT / "mtcars.csv"
MODEL_PATH = REPO_ROOT / "models" / "model.pkl"


def train() -> None:
    logger.info("Loading dataset from %s", DATA_PATH)
    df = pd.read_csv(DATA_PATH)

    X = df[["wt", "hp"]]
    y = df["mpg"]

    model = LinearRegression()
    model.fit(X, y)
    logger.info("Model trained — intercept=%.4f, coef=%s", model.intercept_, model.coef_)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)


if __name__ == "__main__":
    train()
