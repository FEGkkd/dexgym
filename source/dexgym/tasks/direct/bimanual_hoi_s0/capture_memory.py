"""Warp graph capture on GPUs without CUDA memory pools (virtualised cards).

Warp serves arrays that a captured graph creates from the CUDA memory pool, and refuses to allocate them when
the driver has none. This allocator reserves one arena up front and hands out pieces of it during a capture.
Outside a capture it is the ordinary CUDA allocator.
"""

import os

ALIGNMENT = 256


class CaptureArena:
    """Bump allocation during a capture; a piece is reused only inside the capture that created it.

    A finished graph keeps writing to its pieces on every launch, so they are never returned to anyone else.
    """

    deallocate_requires_context_guard = True

    def __init__(self, base, size, capture_id):
        self.base, self.size, self.capture_id = base, size, capture_id
        self.ptr = base.allocate(size)
        self.used = 0
        self.owner = {}      # piece -> (capture, bytes)
        self.free = {}       # (capture, bytes) -> pieces
        self.deferred = []   # ordinary blocks released during a capture

    def allocate(self, size_in_bytes):
        capture = self.capture_id()
        if capture is None:
            self._flush()
            return self.base.allocate(size_in_bytes)
        size = max(1, -(-size_in_bytes // ALIGNMENT)) * ALIGNMENT
        pieces = self.free.get((capture, size))
        if pieces:
            return pieces.pop()
        if self.used + size > self.size:
            raise RuntimeError(f"Capture arena is full ({self.size >> 20} MiB); raise DEXGYM_CAPTURE_ARENA_GB; {self.summary()}")
        ptr = self.ptr + self.used
        self.used += size
        self.owner[ptr] = capture, size
        return ptr

    def deallocate(self, ptr, size_in_bytes):
        capture = self.capture_id()
        if ptr in self.owner:
            if capture is not None and self.owner[ptr][0] == capture:
                self.free.setdefault(self.owner[ptr], []).append(ptr)
        elif capture is None:
            self._flush()
            self.base.deallocate(ptr, size_in_bytes)
        else:
            self.deferred.append((ptr, size_in_bytes))

    def summary(self):
        """MiB handed out per capture, and what of it is free again, to size the arena."""
        total = {}
        for capture, size in self.owner.values():
            total[capture] = total.get(capture, 0) + size
        free = {}
        for (capture, size), pieces in self.free.items():
            free[capture] = free.get(capture, 0) + size * len(pieces)
        return {str(k): (v >> 20, free.get(k, 0) >> 20) for k, v in total.items()}

    def _flush(self):
        while self.deferred:
            self.base.deallocate(*self.deferred.pop())


def enable_capture(device):
    """Install the arena on a CUDA device that has no memory pools; returns it, or None where Warp needs no help."""
    import warp as wp

    wp.init()
    from warp._src.context import runtime   # None until Warp is initialised

    device = wp.get_device(str(device))
    if not device.is_cuda or device.is_mempool_supported:
        return None
    if isinstance(device._custom_allocator, CaptureArena):
        return device._custom_allocator

    def capture_id():
        if not device.is_capturing:
            return None
        return int(runtime.core.wp_cuda_stream_get_capture_id(device.stream.cuda_stream))

    size = int(float(os.environ.get("DEXGYM_CAPTURE_ARENA_GB", 4)) * 2**30)
    arena = CaptureArena(device.default_allocator, size, capture_id)
    wp.set_device_allocator(device, arena)
    return arena


def arena_used(device):
    """Bytes of the arena handed out so far, or None without one: what DEXGYM_CAPTURE_ARENA_GB really has to hold."""
    import warp as wp

    arena = getattr(wp.get_device(str(device)), "_custom_allocator", None)
    return arena.used if isinstance(arena, CaptureArena) else None
