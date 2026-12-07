
import numpy as np
from scipy.spatial import cKDTree

#This contains classes for sampling points inside ellipsoids or spheres, which is used for dose uncertainty.

class EllipsoidKernelSampler:
    """
    Find points inside spherical or ellipsoidal sampling regions.

    The sampler works in physical coordinates (mm), rather than
    voxel indices. This allows it to handle images with different
    voxel spacings.

    The ellipsoids are aligned with the physical x, y and z axes.

    A spatial search tree is constructed once and reused for all
    subsequent kernel searches.
    """

    def __init__(self, points_mm: np.ndarray)->None:
        """
        Parameters
        ----------
        points_mm : array-like, shape (N, 3)
            Physical coordinates of the points to search.

            For dose mapping, these would typically be the physical
            coordinates of voxels in the original dose distribution.
        """

        # Convert the input to a NumPy float array for consistent coordinate calculations.
        self.points = np.asarray(points_mm, dtype=float)

        if self.points.ndim != 2 or self.points.shape[1] != 3 or not len(self.points):
            raise ValueError("Expected an array of shape (N, 3)")

        # Build a KD-tree to accelerate spatial searches.
        #ckdtree provides an index into a set of k dimentional points, which can be used to rapidly look up the nearest neighbout of any point
        #documentration here https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html
        self.tree = cKDTree(self.points)

    def nearest_index(self, centre_mm:np.ndarray)->int:
        """
        Find the point closest to a specified physical location.

        Parameters
        ----------
        centre_mm : array-like, shape (3,)
            Physical coordinates of the search location.

        Returns
        -------
        int
            Index of the nearest point in self.points.
        """

        # query() returns both the distance and the point index.
        # We only need the index.
        return int(self.tree.query(centre_mm)[1])

    def indices_inside(self, centre_mm: np.ndarray, radii_mm: np.ndarray)-> np.ndarray:
        """
        Find all points inside an axis-aligned ellipsoid. Main logic here is as follows:
        1. Find candidate points within the largest radius.
        2. Calculate the absolute displacement of each candidate point from the ellipsoid centre along x, y, z.
        3. Handle axes with zero radius.
        4. Test the ellipsoid equation. 

        Parameters
        ----------
        centre_mm : array-like, shape (3,)
            Physical coordinates of the ellipsoid centre.

        radii_mm : array-like, shape (3,)
            Ellipsoid radii along the x, y and z axes (mm).

            Equal radii produce a sphere. Zero radii are allowed
            and constrain points to the corresponding centre plane.

        Returns
        -------
        np.ndarray
            Indices of points inside or on the ellipsoid boundary.
            These indices refer to the original self.points array.
        """

        centre = np.asarray(centre_mm, dtype=float)
        radii = np.broadcast_to(np.asarray(radii_mm, dtype=float), (3,))

        if (radii < 0).any():
            raise ValueError("Radii cannot be negative")

        # STEP 1: Find candidate points within the largest radius.
        #
        # The ellipsoid always fits inside a sphere whose radius
        # is the largest of its three radii.
        #
        # Searching this sphere first avoids checking every point
        # in the dataset. A small tolerance includes boundary points.
        candidates = self.tree.query_ball_point(
            centre, float(radii.max()) + 1e-6
        )

        if not candidates:
            return np.empty(0, dtype=int)

        candidates = np.asarray(candidates, dtype=int)

        # STEP 2: Calculate the absolute displacement of each
        # candidate point from the ellipsoid centre along x, y, z.
        offsets = np.abs(self.points[candidates] - centre)

        #offsets can also be interpreted as absolute components of the vectors from the ellipsoid center to each candidate points
 
        # STEP 3: Handle axes with zero radius.
        #
        # If an axis has zero radius, a point must lie on the
        # centre plane for that axis (within numerical tolerance).
        zero_axes = radii == 0 #will be false for all three axis if ellipsoid not on a plane
        on_zero_axes = np.all(
            offsets[:, zero_axes] <= 1e-6, axis=1
        ) # np.all() will return true for every row when there are no zero axes, so this works for both cases. this is a bit of an unintuitive behavior to be aware of

        # STEP 4: Test the ellipsoid equation.
        #
        # A point is inside an ellipsoid when:
        #
        #   ((delta x)/rx)^2 + ((delta y)/ry)^2 + ((delta z)/rz)^2 <= 1
        #  
        # Zero-radius axes are excluded from the division because
        # they have already been handled in STEP 3.
        terms = np.zeros_like(offsets)


        #offsets[:, ~zero_axes] selects every point but only the columns corresponding to nonzero radii.
    
        terms[:, ~zero_axes] = (
            offsets[:, ~zero_axes] / radii[~zero_axes]
        ) ** 2 #reminder, element divides corresponding calyes in the radii array
        #e.g. if you have radii [3,2,5] as ellipsoid radii, and offsets [1,2,3] and [4,5,6] for two candidate points, 
        # then the terms array will be 
        # [[(1/3)^2, (2/2)^2, (3/5)^2], [(4/3)^2, (5/2)^2, (6/5)^2]] = [[0.1111, 1, 0.36], [1.7777, 6.25, 1.44]] and then the s
        # sum of each row will later be compared to 1 to determine if the point is inside the ellipsoid or not. 

        #very important line, 
        inside = on_zero_axes & (
            terms.sum(axis=1) <= 1.0 + 1e-9
        )

        # Return indices into the original point array.
        # These can be used to retrieve corresponding dose values.
        return candidates[inside]
