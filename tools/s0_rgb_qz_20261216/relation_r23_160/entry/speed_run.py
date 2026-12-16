"""Timing only: rel_train.run with checkpoint writes disabled (save/restore is covered by the smoke test).
usage: same arguments as rel_train.py."""
import sys
import rel_train
rel_train.save = lambda *a, **k: print("SAVE_SKIPPED", flush=True)
sys.argv[0] = "rel_train.py"
parser_main = compile(open(rel_train.__file__).read().split('if __name__ == "__main__":', 1)[1].replace("\n    ", "\n"), rel_train.__file__, "exec")
exec(parser_main, vars(rel_train))
