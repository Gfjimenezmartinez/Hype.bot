import os
import sys

# Numbered scripts (17_trade_planner.py, 30_live_executor.py, ...) aren't
# valid `import` targets by name, but importlib.import_module works fine on
# them as long as the suite dir is on sys.path -- same pattern
# dashboard/_shared.py already relies on (import_module("17_trade_planner")).
SUITE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)
