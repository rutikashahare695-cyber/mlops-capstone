from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input


def build_classifier_model(input_dim: int, num_classes: int) -> Sequential:
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model