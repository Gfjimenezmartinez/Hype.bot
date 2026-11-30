import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _predmkt_fits_synchronous():
    """core/predmkt/bgfit.py fits models in a background thread in production; in tests every
    fit runs inline and the cache starts empty, so monkeypatched inputs are always used."""
    from core.predmkt import bgfit
    bgfit.SYNC["on"] = True
    bgfit.clear()
    yield
    bgfit.clear()
