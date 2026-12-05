from contextlib import contextmanager
from time import perf_counter


class Profiler:
    """
    Time per phase summed over all steps.
    Nested with prof("PSI"): with prof("K"): gives "PSI" and "PSI/K". enable = False, no measurment (is an overhead test)
    """
    def __init__(self, enabled: bool = True):
        self.enabled, self.times, self.calls, self._stack = enabled, {}, {}, []

    @contextmanager
    def __call__(self, phase):
        if not self.enabled:
            yield # no measurement
            return
        name = "/".join([*self._stack, phase])
        self._stack.append(phase)
        t0 = perf_counter()
        try:
            yield
        finally:
            dt = perf_counter() - t0
            self._stack.pop()
            self.times[name] = self.times.get(name, 0.0) + dt
            self.calls[name] = self.calls.get(name, 0) + 1