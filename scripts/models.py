# scripts/models.py
from typing import Optional
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.optimizers import Adam, SGD, RMSprop

def _make_optimizer(name: str, clipnorm: Optional[float] = None):
    name = name.lower()
    common = {} if clipnorm is None else {"clipnorm": clipnorm}
    if name == "adam":
        return Adam(**common)
    if name == "sgd":
        return SGD(**common)
    if name == "rmsprop":
        return RMSprop(**common)
    raise ValueError(f"Unknown optimizer {name}")

def build_model(
    model_type: str = "LSTM",
    activation: str = "tanh",
    optimizer: str = "adam",
    input_length: int = 50,
    vocab_size: int = 10_000,
    embed_dim: int = 100,
    hidden_size: int = 64,
    dropout: float = 0.5,
    clipnorm: Optional[float] = None
):
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=embed_dim))

    mt = model_type.upper()
    if mt == "RNN":
        model.add(SimpleRNN(hidden_size, activation=activation, return_sequences=True))
        model.add(SimpleRNN(hidden_size, activation=activation))
    elif mt == "LSTM":
        model.add(LSTM(hidden_size, activation=activation, return_sequences=True))
        model.add(LSTM(hidden_size, activation=activation))
    elif mt == "BILSTM" or mt == "BILSTM".upper():
        model.add(Bidirectional(LSTM(hidden_size, activation=activation, return_sequences=True)))
        model.add(Bidirectional(LSTM(hidden_size, activation=activation)))
    else:
        raise ValueError("model_type must be one of: RNN, LSTM, BiLSTM")

    model.add(Dropout(dropout))
    model.add(Dense(1, activation="sigmoid"))

    opt = _make_optimizer(optimizer, clipnorm=clipnorm)
    model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"])
    return model
