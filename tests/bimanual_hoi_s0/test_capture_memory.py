import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.capture_memory import CaptureArena


class Base:
    def __init__(self):
        self.next, self.live = 1 << 20, {}

    def allocate(self, size):
        ptr, self.next = self.next, self.next + size + 4096
        self.live[ptr] = size
        return ptr

    def deallocate(self, ptr, size):
        assert self.live.pop(ptr) == size


def test_pieces_are_reused_only_inside_their_own_capture():
    base, now = Base(), [None]
    arena = CaptureArena(base, 4096, lambda: now[0])
    outside = arena.allocate(100)
    now[0] = 1
    a = arena.allocate(100)
    b = arena.allocate(100)
    assert b - a == 256
    arena.deallocate(a, 100)
    assert arena.allocate(200) == a
    arena.deallocate(outside, 100)
    assert outside in base.live          # nothing is returned to CUDA during a capture
    now[0] = 2
    arena.deallocate(b, 100)
    assert arena.allocate(100) not in (a, b)
    now[0] = None
    arena.deallocate(a, 200)
    arena.allocate(8)
    assert outside not in base.live
    now[0] = 1
    assert arena.allocate(100) not in (a, b)
    with pytest.raises(RuntimeError, match="arena is full"):
        arena.allocate(8192)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_captured_graph_with_a_temporary_and_a_loop_matches_direct_execution():
    import warp as wp
    from dexgym.tasks.direct.bimanual_hoi_s0.capture_memory import enable_capture

    enable_capture("cuda:0")

    @wp.kernel
    def add(x: wp.array(dtype=float), y: wp.array(dtype=float), out: wp.array(dtype=float)):
        out[wp.tid()] = x[wp.tid()] + y[wp.tid()]

    @wp.kernel
    def tick(n: wp.array(dtype=int)):
        n[0] = n[0] - 1

    with wp.ScopedDevice("cuda:0"):
        x, n = wp.ones(64, dtype=float), wp.zeros(1, dtype=int)

        def body():
            t = wp.empty(64, dtype=float)
            wp.launch(add, 64, inputs=[x, x], outputs=[t])
            wp.copy(x, t)
            wp.launch(tick, 1, inputs=[n])

        def run():
            t = wp.zeros(64, dtype=float)
            wp.launch(add, 64, inputs=[x, t], outputs=[x])
            n.fill_(3)
            wp.capture_while(n, body)

        run()
        assert x.numpy()[0] == 8.
        with wp.ScopedCapture() as capture:
            run()
        for expected in (64., 512.):
            wp.capture_launch(capture.graph)
            assert (x.numpy() == expected).all()
