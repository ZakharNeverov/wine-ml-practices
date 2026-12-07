from time import perf_counter
from typing import Self


class TimeLogger:
    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> Self:
        self.start = perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        print(f"{self.name}: {perf_counter() - self.start:.3f}s")
