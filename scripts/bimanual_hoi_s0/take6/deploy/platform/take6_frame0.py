"""take6 (one hand, two hands, the other hand) on the paired operator console: its own policy directory, texts and opening of the hands.

Everything else, all stops included, is the pose-policy mode of the block task (pose_frame0.py). That task's files are not touched:
take6 has its own ~/dexgym/tools/pose_policy_take6 with its own inference code, settings and policies.
Order of a run: the hands open a little, the operator puts the block into the LEFT hand and keeps hold of it, Close, let go, Start.
"""
from pathlib import Path

import numpy as np

import pose_frame0 as base

DIR = Path.home()/'dexgym/tools/pose_policy_take6'
OPEN_DEG = 15.           # as in the simulated runs (check_sim.py, "open"): every bending joint, the thumb's first joint too, that much wider while the block goes in
BENDING = np.tile([True, False, True, True], 10)
WORDS = (('可点「合拢」', '请把方块放进左手并扶住，再点「合拢」'), ('合拢保持，请把方块放进双手里', '合拢保持，左手应已握住方块，请慢慢松手离开，再点「开始策略」'))


class Take6FrameZero(base.PoseFrameZero):
    def __init__(self):
        base.DIR = DIR       # read by load(), the policy process and its launcher; one worker process serves one mode only
        super().__init__()
        if self.bundle.info['observation'] != 1205:
            raise ValueError('不是 take6 的策略包：'+self.placement.source)
        self.label = '位姿策略 · take6 · %s · 准备 / 放方块 / 合拢 / 开始策略 · %s' % (self.bundle.label, self.placement.profile_id)

    def open_hand(self, q):
        """The hands while the block goes into the left one."""
        q = np.array(q, float)
        q[BENDING] -= np.radians(OPEN_DEG)
        limits = self.bundle.d['finger_range']
        return np.clip(q, limits[:, 0], limits[:, 1])

    @staticmethod
    def say(text):
        text = base.PoseFrameZero.say(text)
        for a, b in WORDS:
            text = text.replace(a, b)
        return text
