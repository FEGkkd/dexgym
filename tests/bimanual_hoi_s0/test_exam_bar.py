import importlib.util, pathlib, sys
P = pathlib.Path(__file__).resolve().parents[2]/'scripts/bimanual_hoi_s0/cube1_wristobs/deploy/study_20261225/bar3.py'


def rule():
    argv, sys.argv = sys.argv, ['bar3.py']
    try: s = importlib.util.spec_from_file_location('bar3', P); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    finally: sys.argv = argv
    return m


def test_the_bar_compares_hand_by_hand():
    m = rule(); keys = [(g, str(i)) for g in m.GROUPS for i in range(20)]; ref = {k: (int(k[1]) < 15, int(k[1]) < 10) for k in keys}
    assert not m.verdict(ref, ref)[0]                                          # equal is not better
    better = {k: (int(k[1]) < 17, int(k[1]) < 12) for k in keys}; assert m.verdict(better, ref)[0]
    one = dict(better); one['short', '0'] = one['short', '1'] = (False, False); assert m.verdict(one, ref)[0]          # two hands lost in one group: chance
    many = {k: ((True, True) if k[0] != 'short' else (False, False)) for k in keys}; ok, why, _ = m.verdict(many, ref); assert not ok and 'short' in why
    main = {k: ((True, True) if k[0] != 'main' else (False, False)) for k in keys}; ok, why, _ = m.verdict(main, ref)
    assert not ok and 'main within 30' in why and 'main kept' not in why       # the main group counts only by its angle
