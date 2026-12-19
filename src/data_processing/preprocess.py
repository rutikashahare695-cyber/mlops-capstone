from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.utils_logger import get_logger

logger = get_logger(__name__)


def run_preprocessing(input_csv: str, target_col: str, output_dir: str = "data/processed") -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv).dropna()
    X = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).fillna(0.0).to_numpy(dtype=np.float32)
    y = pd.factorize(df[target_col])[0].astype(np.int64)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    np.save(out_path / "X_train.npy", X_train)
    np.save(out_path / "X_val.npy", X_val)
    np.save(out_path / "X_test.npy", X_test)
    np.save(out_path / "y_train.npy", y_train)
    np.save(out_path / "y_val.npy", y_val)
    np.save(out_path / "y_test.npy", y_test)
    logger.info(f"Saved processed arrays to {out_path}")


if __name__ == "__main__":
    raw_files = list(Path("data/raw").glob("*.csv"))
    if raw_files:
        csv_file = raw_files[0]
        target = pd.read_csv(csv_file, nrows=1).columns[-1]
        run_preprocessing(str(csv_file), target)
    else:
        logger.warning("No CSV file found in data/raw/")