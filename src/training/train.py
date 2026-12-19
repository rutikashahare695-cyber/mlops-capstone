from pathlib import Path
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
try:
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint  # type: ignore[reportMissingModuleSource]
except ImportError:
    from keras.callbacks import EarlyStopping, ModelCheckpoint
from src.models.model import build_classifier_model
from src.utils_logger import get_logger

logger = get_logger(__name__)
ARTIFACT_DIR = Path("artifacts")


def load_or_prepare_data():
    processed_dir = Path("data/processed")
    x_train_path = processed_dir / "X_train.npy"
    y_train_path = processed_dir / "y_train.npy"
    x_val_path = processed_dir / "X_val.npy"
    y_val_path = processed_dir / "y_val.npy"

    if x_train_path.exists() and y_train_path.exists():
        logger.info("Loading processed data from data/processed/")
        X_train = np.load(x_train_path)
        y_train = np.load(y_train_path)
        X_val = np.load(x_val_path) if x_val_path.exists() else None
        y_val = np.load(y_val_path) if y_val_path.exists() else None
        if X_val is None or y_val is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
        return X_train, X_val, y_train, y_val

    logger.warning("Processed .npy files not found; generating sample data for smoke test.")
    X, y = make_classification(
        n_samples=1000, n_features=10, n_informative=6, n_classes=3, random_state=42
    )
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return train_test_split(X, y, test_size=0.2, random_state=42)


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_val, y_train, y_val = load_or_prepare_data()
    num_classes = int(len(np.unique(y_train)))

    model = build_classifier_model(input_dim=X_train.shape[1], num_classes=num_classes)
    checkpoint_path = ARTIFACT_DIR / "best_model.keras"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(filepath=str(checkpoint_path), monitor="val_loss", save_best_only=True),
    ]

    logger.info("Starting model training...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=25,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    logger.info(f"Best model saved to {checkpoint_path} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")


if __name__ == "__main__":
    main()