import collections
import threading

import pandas as pd


class StreamingBuffer:

    def __init__(self, maxsize: int = 1000) -> None:
        self._maxsize = maxsize
        self._features: collections.deque[dict] = collections.deque(maxlen=maxsize)
        self._labels: collections.deque[str] = collections.deque(maxlen=maxsize)
        self._lock = threading.Lock()

    def add(self, features: dict, label: str) -> None:
        with self._lock:
            self._features.append(features)
            self._labels.append(label)

    def get_features_df(self) -> pd.DataFrame:
        with self._lock:
            return pd.DataFrame(list(self._features))

    def get_labels(self) -> list[str]:
        with self._lock:
            return list(self._labels)

    def __len__(self) -> int:
        with self._lock:
            return len(self._features)
