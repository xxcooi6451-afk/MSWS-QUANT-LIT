from .exceptions import DataLookAheadError


class PITDatasetView:
    def __init__(self, bars):
        self._bars = list(bars)

    @property
    def bars(self):
        return list(self._bars)

    def check_as_of(self, as_of, simulation_time):
        if as_of > simulation_time:
            raise DataLookAheadError(
                f"as_of={as_of} exceeds simulation_time={simulation_time}"
            )
