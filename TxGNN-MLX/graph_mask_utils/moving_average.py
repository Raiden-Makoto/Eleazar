# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/graphmask/moving_average.py


class MovingAverage:
    window_size: int | None
    current_value: float
    observations: list[float]
    observation_count: int
    use_window: bool

    def __init__(self, window_size: int | None = None, use_window: bool = True) -> None:
        if use_window and (
            window_size is None or isinstance(window_size, bool) or window_size <= 0
        ):
            raise ValueError(
                "window_size must be a positive integer when use_window=True"
            )
        self.window_size = window_size
        self.current_value = 0.0
        self.observation_count = 0
        self.use_window = use_window
        self.observations = (
            [0.0] * window_size if (use_window and window_size is not None) else []
        )

    def register(self, observation: float) -> None:
        obs = float(observation)
        if self.use_window and self.window_size is not None:
            current_window_idx = self.observation_count % self.window_size
            insert_value = obs / self.window_size
            if self.observation_count >= self.window_size:
                drop_value = self.observations[current_window_idx]
                self.current_value += insert_value - drop_value
            else:
                self.current_value += (obs - self.current_value) / (
                    self.observation_count + 1
                )
            self.observations[current_window_idx] = insert_value
        else:
            self.current_value += (obs - self.current_value) / (
                self.observation_count + 1
            )
        self.observation_count += 1

    def get_value(self) -> float:
        return self.current_value
