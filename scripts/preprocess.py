# scripts/preprocess.py
import re
from typing import Tuple, List
import numpy as np
import tensorflow_datasets as tfds
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

_CLEAN_RE = re.compile(r"[^a-z0-9\s]+")

def _clean_text(s: str) -> str:
    s = s.lower()
    s = _CLEAN_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _tfds_to_lists(split: str) -> Tuple[List[str], List[int]]:
    ds = tfds.load("imdb_reviews", split=split, as_supervised=True)
    texts, labels = [], []
    for txt, lab in tfds.as_numpy(ds):
        texts.append(_clean_text(txt.decode("utf-8")))
        labels.append(int(lab))
    return texts, labels

def load_and_tokenize(num_words=10_000, maxlen=50):
    train_texts, train_labels = _tfds_to_lists("train")
    test_texts, test_labels = _tfds_to_lists("test")

    tok = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tok.fit_on_texts(train_texts)

    X_train = tok.texts_to_sequences(train_texts)
    X_test  = tok.texts_to_sequences(test_texts)

    X_train = pad_sequences(X_train, maxlen=maxlen, padding="pre", truncating="pre")
    X_test  = pad_sequences(X_test,  maxlen=maxlen, padding="pre", truncating="pre")
    y_train = np.array(train_labels, dtype=np.int32)
    y_test  = np.array(test_labels,  dtype=np.int32)

    return X_train, y_train, X_test, y_test, tok
