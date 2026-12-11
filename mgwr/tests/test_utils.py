import numpy as np
import pytest

from mgwr.utils import shift_colormap

mpl = pytest.importorskip("matplotlib")


def test_shift_colormap():
    cmap = mpl.colormaps["seismic"]
    new_cmap = shift_colormap(
        cmap, start=0.0, midpoint=0.6, stop=1.0, name="mgwr_test_shifted"
    )

    assert new_cmap.name == "mgwr_test_shifted"
    assert "mgwr_test_shifted" in mpl.colormaps
    # the middle of the original colormap now sits at the new midpoint
    np.testing.assert_allclose(new_cmap(0.6), cmap(0.5), atol=0.01)
    np.testing.assert_allclose(new_cmap(0.0), cmap(0.0))
    np.testing.assert_allclose(new_cmap(1.0), cmap(1.0))

    # calling it again with the same name does not fail
    shift_colormap(cmap, midpoint=0.4, name="mgwr_test_shifted")
