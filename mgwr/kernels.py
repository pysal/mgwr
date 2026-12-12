# GWR kernel function specifications

__author__ = "Taylor Oshan tayoshan@gmail.com"

import warnings

import numpy as np

# adaptive specifications should be parameterized with nn-1 to match original gwr
# implementation. That is, pysal counts self neighbors with knn automatically.

# Soft dependency of numba's njit
try:
    from numba import njit
except ImportError:

    def njit(func):
        return func


@njit
def local_cdist(coords_i, coords, spherical):
    """Compute Haversine (spherical=True) or Euclidean
    (spherical=False) distance for a local kernel.
    """
    if spherical:
        d_lat = np.radians(coords[:, 1] - coords_i[1])
        d_lon = np.radians(coords[:, 0] - coords_i[0])
        lat1 = np.radians(coords[:, 1])
        lat2 = np.radians(coords_i[1])
        a = (
            np.sin(d_lat / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin(d_lon / 2) ** 2
        )
        c = 2 * np.arcsin(np.sqrt(a))
        r = 6371.0
        return r * c
    else:
        return np.sqrt(np.sum((coords_i - coords) ** 2, axis=1))


class Kernel:
    """
    GWR kernel function specifications.

    """

    def __init__(
        self,
        i,
        data,
        bw=None,
        fixed=True,
        function="triangular",
        eps=1.0000001,
        ids=None,  # noqa: ARG002  -- Unused method parameter
        points=None,
        spherical=False,
    ):

        if ids is not None:
            warnings.warn(
                "The 'ids' parameter is not used and will be removed.",
                FutureWarning,
                stacklevel=2,
            )

        if points is None:
            self.dvec = local_cdist(data[i], data, spherical).reshape(-1)
        else:
            self.dvec = local_cdist(points[i], data, spherical).reshape(-1)

        self.function = function.lower()
        bw = np.asarray(bw).reshape(-1)[0]

        if fixed:
            self.bandwidth = float(bw)
        else:
            self.bandwidth = (
                np.partition(self.dvec, int(bw) - 1)[int(bw) - 1] * eps
            )  # partial sort in O(n) Time

        self.kernel = self._kernel_funcs(self.dvec / self.bandwidth)

        if self.function == "bisquare":  # Truncate for bisquare
            self.kernel[(self.dvec >= self.bandwidth)] = 0

    def _kernel_funcs(self, zs):
        # functions follow Anselin and Rey (2010) table 5.4
        if self.function == "triangular":
            return 1 - zs
        elif self.function == "uniform":
            return np.ones(zs.shape) * 0.5
        elif self.function == "quadratic":
            return (3.0 / 4) * (1 - zs**2)
        elif self.function == "quartic":
            return (15.0 / 16) * (1 - zs**2) ** 2
        elif self.function == "gaussian":
            return np.exp(-0.5 * (zs) ** 2)
        elif self.function == "bisquare":
            return (1 - (zs) ** 2) ** 2
        elif self.function == "exponential":
            return np.exp(-zs)
        else:
            print("Unsupported kernel function", self.function)
