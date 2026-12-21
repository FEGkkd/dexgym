"""25–30 Hz exposure clock for the 50 Hz S0 loop. All times are in ms."""
import numpy as np
from timing23 import Clock


# (transport in frames, processing time, half-width of uniform jitter)
_PROFILES = {
    "fresh": (0., 0., 0.),
    "low": (3., 3., .5),
    "mid": (3.5, 8., 2.),
    "high": (4., 14., 3.),
}


class Clock24(Clock):
    def __init__(self, seed, fps, level):
        super().__init__(seed, "sync")
        self.fps = float(fps)
        if not 25. <= self.fps <= 30.:
            raise ValueError("fps must be in [25, 30]")
        self.profile = level
        if level == "rand":
            # One host per episode. Interpolate between the fixed scenarios
            # on a separate stream to preserve paired camera phases.
            n = np.random.default_rng(48015 + seed).uniform(3., 4.)
            work = np.interp(n, [3., 3.5, 4.], [3., 8., 14.])
            jitter = np.interp(n, [3., 3.5, 4.], [.5, 2., 3.])
        elif level in _PROFILES:
            n, work, jitter = _PROFILES[level]
        else:
            raise ValueError(f"unknown camera level {level!r}")

        # Match Stage 2.3's RNG order and frame IDs, including pre-roll.
        control = self.timestamps
        rng = np.random.default_rng(38015 + seed)
        period = 1000. / self.fps
        ticks = np.arange(-30, 1300)
        capture = ticks * period + rng.uniform(0., period)
        arrival = capture + (n * period + work) + rng.uniform(-jitter, jitter, len(ticks))
        assert np.all(np.diff(arrival) > 0.) and np.all(arrival >= capture)
        assert arrival[0] <= control[0] and arrival[-1] > control[-1]
        self.frame = np.searchsorted(arrival, control, side="right") - 1
        assert np.all(arrival[self.frame] <= control)
        self.timestamps = capture[self.frame]

    def features(self, f):
        """Age / 220, repeat flag, latest distinct capture gap / 40,
        and time since first use of this frame / 40. Unknown gap starts at 0.
        """
        if not 0 <= f < len(self.frame):
            raise IndexError(f)
        start = f
        while start > 0 and self.frame[start - 1] == self.frame[f]:
            start -= 1
        t = self.timestamps[f]
        gap = t - self.timestamps[start - 1] if start else 0.
        return np.array([(20. * f - t) / 220., f != start,
                         gap / 40., 20. * (f - start) / 40.], dtype=np.float32)
