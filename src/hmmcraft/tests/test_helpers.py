"""The helpers of the test package (``hmmcraft/tests/__init__.py``)."""

import numpy as np

from . import value_bytes


def test_value_bytes_ignore_the_padding_of_an_extended_float():
    """Two arrays of the same values give the same value bytes, whatever
    the padding an x87 extended float leaves in its storage holds."""
    a = np.arange(4, dtype=np.longdouble) / 3
    b = a.copy()
    width = a.dtype.itemsize
    if np.finfo(np.longdouble).nmant == 63 and width > 10:
        b.view(np.uint8).reshape(-1, width)[:, 10:] = 0xA5
        assert a.tobytes() != b.tobytes()
        assert value_bytes(a) == value_bytes(b)
    else:
        assert value_bytes(a) == a.tobytes()
    assert value_bytes(a) != value_bytes(a + 1)
    assert value_bytes(np.arange(3.0)) == np.arange(3.0).tobytes()
