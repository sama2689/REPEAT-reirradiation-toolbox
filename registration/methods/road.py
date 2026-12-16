"""ROAD: registration-uncertainty-aware mapping of C1 dose onto C2 anatomy.

Naming conventions
------------------
C1 : earlier treatment course (the source CT, organ masks and delivered dose).
C2 : later treatment course (the CT/grid receiving the mapped C1 dose).
DIR1, DIR2, ... : registrations supplied for each organ, in list order.
    Every DIR transform must map physical C2 points **back to C1** (C2 -> C1).
    DIR1 must be the same global CT registration for every organ in a run.
    It provides the conventional mapped dose used as ROAD's minimum dose.
KS1, KS2, KS3, KS4 : the successive ROAD kernel stages, not registration IDs.

Variable conventions
--------------------
* ``c1_*`` and ``c2_*`` identify the dataset / physical coordinate space.
* ``c2_organ_voxel_centres`` contains the physical XYZ centres of C2 organ
  voxels (the points that each DIR transforms into C1).
* ``dir_predicted_c1_points`` contains each DIR's predicted C1 positions for
  every C2 organ voxel (array shape: number of DIRs, C2 voxels, XYZ).
* ``c1_organ_dose_voxel_centres`` contains the physical XYZ centres of the C1
  dose voxels belonging to the C1 organ. ``c1_organ_dose_values`` has their
  doses in the same order (one value per centre).
* ``*_organ_voxel_ids`` are integer row positions in those organ-only arrays,
  NOT full-grid XYZ indices.
* ``ks1_c1_centres`` contains the weighted consensus positions in C1.
* ``ks1_doses_c2``, ``ks2_doses_c2``, etc. holds C1 dose values assigned to C2 organ voxels by KS N.
* ``dir1_dose_c2_full`` is the conventional dose mapped by DIR1 onto the
  full C2 grid. DIR1 is the same shared CT registration for every organ,
  so this dose array is calculated just once per ``run()``.
* Physical ``*_points`` / ``*_centres`` are XYZ in millimetres unless stated
  otherwise; ``*_indices`` are voxel indices, and ``*_radii_mm`` are lengths.
* ``*_image`` is a SimpleITK image; ``*_array`` is a NumPy array; ``*_mask``
  is a Boolean NumPy mask. A full-grid dose and organ-only dose vector are
  explicitly distinguished in their names.
* The result dictionary key ``"Baseline"`` means conventional first-DIR
  mapping. It is not an additional ROAD registration or a kernel stage.

Calculation sequence
--------------------
1. For each voxel in the C2 organ, use every DIR to predict its location in C1.
2. KS1: calculate a weighted consensus C1 position and sample the C1 dose.
   Take the larger of that dose and the conventional DIR1-mapped dose.
3. KS2: construct an ellipsoid from DIR disagreement; take the highest C1 dose
   from eligible C1 organ dose voxels intersecting its volume.
4. KS3: expand ellipsoids that miss all eligible C1 organ dose voxels.
5. KS4: expand selected ellipsoids toward >99% eligible C1 voxel coverage.

C1 and C2 masks may have different spacing, origins, directions and sizes.
C1 RTDOSE grids must be axis-aligned in patient LPS space (90-degree rotations
and axis flips are allowed); oblique C1 RTDOSE grids are not yet supported.
Input C1 dose must be in Gy; no DICOM DoseGridScaling or BED/EQD2 is applied.
ROAD does not independently validate registration accuracy.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from registration.methods.resample import Resample


# Reading order: public ROAD workflow, result container, kernel sampling,
# then low-level coordinate helpers. The ROAD stages themselves remain KS1–KS4.
# Python resolves the referenced helper classes and functions when methods run.

# Calculation order. Earlier stages are prerequisites for later ones.
STAGES = ("KS1", "KS2", "KS3", "KS4")


class ROAD:
    """Run ROAD stages KS1–KS4 for organs with C1 and C2 masks.

    This class handles kernel construction and dose sampling *after* the
    registrations have already been generated. The transforms may come from
    any registration method; their direction and physical coordinates must
    nevertheless be consistent.

    Typical use
    -----------
    >>> road = ROAD(c1_dose, c2_grid)
    >>> results = road.run(
    ...     contours={"Cord": (c1_cord_mask, c2_cord_mask)},
    ...     registrations={"Cord": [ct_bspline, demons, cord_bspline]},
    ... )
    >>> results["Cord"].save("road_results")

    Parameters
    ----------
    c1_dose : sitk.Image
        C1 RTDOSE already converted to **Gy**. The image retains its native
        physical geometry, but ROAD never applies DICOM DoseGridScaling.
    c2_grid : sitk.Image
        Image defining the desired C2 output grid. This can be a resampled
        analysis grid and need not be either registration's cropped CT.
    expansion_mm : float, default 3.0
        Amount in mm added to **each ellipsoid radius** when a kernel is
        expanded at KS3 or KS4. This increases semi-axis lengths, not the
        ellipsoid's diameter or volume by a fixed amount.
    max_ks3_steps : int, default 100
        Maximum individual 3 mm expansions allowed per KS3 kernel before
        raising an error if it still misses all eligible C1 organ voxels.
    max_ks4_rounds : int, default 10
        Maximum global expansion rounds for KS4. KS4 may finish below the
        >99% coverage goal if this limit is reached; check the diagnostics.

    Notes
    -----
    One ``ROAD`` instance may be reused for different organs and ``run()``
    calls. DIR1 must be the same shared CT registration object for all organs
    in a run. Its conventional mapped C1 dose is calculated just once and used
    as the minimum dose floor when calculating KS1 for each organ.
    """

    def __init__(
        self,
        c1_dose: sitk.Image,
        c2_grid: sitk.Image,
        *,
        expansion_mm: float = 3.0,
        max_ks3_steps: int = 100,
        max_ks4_rounds: int = 10,
    ) -> None:
        """Check the image geometry and kernel-expansion settings.

        Registrations are supplied later, to ``run()``, because each organ
        may have a different complete set of transforms.
        """
        self.c1_dose = c1_dose
        self.c2_grid = c2_grid

        if c1_dose.GetDimension() != 3 or c2_grid.GetDimension() != 3:
            raise ValueError("ROAD expects 3D dose and C2 images")
        if not (np.isfinite(expansion_mm) and expansion_mm > 0):
            raise ValueError("expansion_mm must be positive and finite")
        if max_ks3_steps < 1 or max_ks4_rounds < 1:
            raise ValueError("KS3 steps and KS4 rounds must be positive")

        self.expansion_mm = float(expansion_mm)
        self.max_ks3_steps = int(max_ks3_steps)
        self.max_ks4_rounds = int(max_ks4_rounds)

        # SimpleITK image pixels -> NumPy (z,y,x) dose array, in Gy.
        self._c1_dose_array = sitk.GetArrayFromImage(c1_dose)

    def run(
        self,
        contours: Mapping[str, tuple[sitk.Image, sitk.Image]],
        registrations: Mapping[str, Sequence[sitk.Transform]],
        *,
        up_to_stage: str = "KS4",
    ) -> dict[str, ROADContourResult]:
        """Run ROAD independently for every organ using its complete registrations.

        Parameters
        ----------
        contours : Mapping[str, tuple[sitk.Image, sitk.Image]]
            Each organ name maps to two binary SimpleITK masks, in
            ``(c1_organ_mask, c2_organ_mask)`` order. The masks may be
            on their original CT grids; ROAD resamples them onto the
            C1 dose and C2 analysis grids.
        registrations : Mapping[str, Sequence[sitk.Transform]]
            The COMPLETE set of registrations for each organ, supplied in
            the order you want ROAD to use them. Every organ must have at
            least two transforms, all mapping C2 physical XYZ
            positions (mm) into C1 physical XYZ positions (mm).
            DIR1 (the first transform) must be the SAME CT registration
            object for every organ. It defines the conventional C1 dose
            mapped onto C2, used as the minimum dose for ROAD.

            For example, two general CT registrations plus a different
            organ-specific registration for each organ::

                registrations = {
                    "Cord": [ct_bspline, demons, cord_sdm_bspline],
                    "Brain Stem": [ct_bspline, demons, stem_sdm_bspline],
                }

            If an organ has no specialised registration, it can have just
            the two shared transforms. Dictionary keys must match
            ``contours`` exactly to avoid accidentally omitting an organ.
        up_to_stage : str, default "KS4"
            Last ROAD stage to calculate: "KS1", "KS2", "KS3" or "KS4".
            ROAD calculates and returns every stage up to and including this
            one, together with the conventional DIR1 "Baseline" dose.
            For example, "KS2" returns Baseline, KS1 and KS2.

        Returns
        -------
        dict[str, ROADContourResult]
            One result per organ, containing the conventional Baseline and
            all ROAD stages through ``up_to_stage``. Use ``result.save()``
            to export the dose and kernel maps.

        Examples
        --------
        >>> road = ROAD(c1_dose, c2_grid)
        >>> results = road.run(
        ...     contours={"Cord": (c1_cord, c2_cord)},
        ...     registrations={"Cord": [ct_bspline, demons, cord_sdm]},
        ...     up_to_stage="KS2",
        ... )
        """
        if up_to_stage not in STAGES:
            raise ValueError(f"up_to_stage must be one of {STAGES}")
        if not contours:
            raise ValueError("Pass at least one contour pair")

        # Each organ needs its own explicitly supplied registration list.
        # This also catches misspelled names instead of silently skipping a DIR.
        missing = set(contours) - set(registrations)
        unexpected = set(registrations) - set(contours)
        if missing or unexpected:
            raise ValueError(
                f"Registration keys must match contour names. "
                f"Missing: {sorted(missing)}; unexpected: {sorted(unexpected)}"
            )

        # Check that every organ uses the same DIR1 CT registration.
        # DIR2 and any organ-specific DIRs may differ between organs.
        dir1_transform = None
        for organ_name in contours:
            dir_transforms = registrations[organ_name]
            if len(dir_transforms) < 2:
                raise ValueError(f"{organ_name}: ROAD requires at least two registrations")
            if dir1_transform is None:
                dir1_transform = dir_transforms[0]
            elif dir_transforms[0] is not dir1_transform:
                raise ValueError(f"{organ_name}: DIR1 must be the same shared transform object for every organ")

        # Calculate the conventional C1 dose on the full C2 grid ONCE.
        # DIR1 maps each C2 point back to C1 to sample the original C1 dose.
        # This is the reference dose (minimum floor), not a ROAD kernel result.
        dir1_dose_c2_image = Resample.dose(self.c1_dose, self.c2_grid, dir1_transform)
        dir1_dose_c2_full = sitk.GetArrayFromImage(dir1_dose_c2_image)

        results_by_organ = {}
        for organ_name, mask_pair in contours.items():
            # Pass each organ's full DIR list and the SAME conventional dose.
            # _run_contour runs all ROAD stages through up_to_stage.
            results_by_organ[organ_name] = self._run_contour(
                organ_name,
                mask_pair,
                up_to_stage,
                registrations[organ_name],
                dir1_dose_c2_full,
            )

        return results_by_organ

    def _run_contour(
        self,
        organ_name: str,
        organ_mask_images: tuple[sitk.Image, sitk.Image],
        up_to_stage: str,
        dir_transforms: Sequence[sitk.Transform],
        dir1_dose_c2_full: np.ndarray,
    ) -> ROADContourResult:
        """Run ROAD for one organ through the selected stage.

        For every voxel in the C2 organ, the supplied DIRs predict corresponding
        positions in C1. KS1 combines those positions into a weighted centre
        and samples C1 dose, retaining the higher conventional DIR1 dose.
        KS2 constructs uncertainty ellipsoids, KS3 expands those missing the
        C1 organ, and KS4 expands selected kernels to improve C1 coverage.

        Parameters
        ----------
        organ_name : str
            Organ name (e.g. "Cord"). Used to identify the result and in errors.
        organ_mask_images : tuple[sitk.Image, sitk.Image]
            Binary organ masks in (C1 mask, C2 mask) order. They may be on
            their original CT grids; ROAD resamples them onto the C1 dose
            grid and C2 output grid, respectively.
        up_to_stage : str
            Last stage to run, selected by ``run()``: "KS1", "KS2", "KS3"
            or "KS4". Every stage from KS1 up to this stage is calculated
            AND returned. The conventional "Baseline" is always included.
        dir_transforms : Sequence[sitk.Transform]
            At least two registrations for this organ, in DIR1, DIR2, ...
            order. Every transform maps a physical C2 XYZ point to its
            predicted physical C1 XYZ point (millimetres). DIR1 is the
            shared CT registration used for conventional dose mapping.
        dir1_dose_c2_full : np.ndarray, shape (Z, Y, X)
            Conventional C1 dose (Gy) mapped onto the entire C2 grid using
            DIR1. It is calculated once in ``run()`` and passed to every organ.
            ROAD uses it as the minimum dose at each C2 organ voxel and
            retains it outside the organ in exported dose images.

        Returns
        -------
        ROADContourResult
            Result for this organ, containing the C2 organ mask, the full-grid
            conventional DIR1 dose, organ-only dose arrays for "Baseline" and
            all calculated KS stages, available KS2-KS4 ellipsoid radii
            and C1 voxel-coverage fractions, plus diagnostics. Each dose
            stage can be exported as a full C2-grid image using
            ``result.dose_image(stage)`` or ``result.save(output_dir)``.

        Notes
        -----
        This is an internal method called by ``run()``, which validates
        the supplied stage names and shared DIR1 registration. All dose
        values are in Gy; physical points and kernel radii are in mm.
        """
        c1_organ_mask_image, c2_organ_mask_image = organ_mask_images

        # Contours can originate on CT grids. Put the C1 contour on the
        # C1 dose grid, and the C2 contour on the C2 grid.
        # > 0 turns the resampled label image into a True/False organ mask.
        c1_organ_mask = sitk.GetArrayFromImage(
            Resample.mask(c1_organ_mask_image, self.c1_dose)
        ) > 0
        c2_organ_mask = sitk.GetArrayFromImage(
            Resample.mask(c2_organ_mask_image, self.c2_grid)
        ) > 0
        if not c1_organ_mask.any() or not c2_organ_mask.any():
            raise ValueError(f"{organ_name}: contour is empty after resampling onto a dose grid")

        # STEP 1: For each C2 organ voxel, apply every DIR (C2 -> C1).
        # Each DIR predicts one corresponding physical position in C1.
        c2_organ_voxel_centres = _voxel_positions(
            self.c2_grid, np.argwhere(c2_organ_mask)
        )

        # For every C2 organ voxel, obtain its predicted C1 position from each DIR.
        # Shape: (DIR, C2 organ voxel, XYZ). Preserve the order of C2 voxels
        # so different DIR predictions always refer to the same voxel.
        dir_predicted_c1_points = np.stack([
            np.asarray(
                [
                    transform.TransformPoint(tuple(point))
                    for point in c2_organ_voxel_centres
                ],
                dtype=float,
            )
            for transform in dir_transforms
        ])
        # Shape: (number of DIRs, number of C2 organ voxels, XYZ).
        if not np.isfinite(dir_predicted_c1_points).all():
            raise ValueError(f"{organ_name}: transform produced non-finite physical coordinates")

        # STEP 2 / KS1: From all predicted C1 locations, calculate a
        # weighted centre and sample C1 dose there. No DIR1 conventional dose
        # mapping or uncertainty ellipsoid is needed to find this centre.
        ks1_sampled_c1_doses, ks1_c1_centres, ks1_weights, ks1_centres_inside_c1_organ = self._calculate_ks1(
            dir_predicted_c1_points, c1_organ_mask
        )

        # The conventional DIR1 dose was calculated once in run() for all organs.
        # Select its C2 organ voxels, then compare with the KS1 sampled dose.
        # ROAD must never assign less dose than this conventional mapping.
        dir1_doses_c2 = dir1_dose_c2_full[c2_organ_mask].copy()

        # Outside the C1 contour, KS1 uses the conventional dose.
        # Inside it, KS1 takes the larger of conventional and sampled dose.
        ks1_doses_c2 = dir1_doses_c2.copy()
        ks1_doses_c2[ks1_centres_inside_c1_organ] = np.maximum(
            ks1_doses_c2[ks1_centres_inside_c1_organ], ks1_sampled_c1_doses[ks1_centres_inside_c1_organ]
        )

        c2_doses_by_stage = {"Baseline": dir1_doses_c2, "KS1": ks1_doses_c2}
        kernel_radii_by_stage: dict[str, np.ndarray] = {}
        c1_voxel_coverage_by_stage: dict[str, float] = {}
        ks4_coverage_history: list[float] = []
        diagnostics: dict[str, object] = {
            "C1 organ dose voxels": int(np.count_nonzero(c1_organ_mask)),
            "C2 organ voxels": len(c2_organ_voxel_centres),
            "KS1 centres inside C1 organ": int(ks1_centres_inside_c1_organ.sum()),
        }

        # KS1 is complete. If stopping here, do not construct
        # the C1-voxel search tree required by KS2-KS4.
        if up_to_stage == "KS1":
            return self._finish(organ_name, c2_organ_mask, c2_doses_by_stage, kernel_radii_by_stage,
                                c1_voxel_coverage_by_stage, ks4_coverage_history, diagnostics,
                                dir1_dose_c2_full)

        # KS2-KS4 search eligible C1 organ dose voxels around each kernel.
        # Row i in these two arrays always refers to the same C1 dose voxel.
        c1_organ_dose_voxel_centres = _voxel_positions(
            self.c1_dose, np.argwhere(c1_organ_mask)
        )
        c1_organ_dose_values = self._c1_dose_array[c1_organ_mask]
        c1_organ_dose_voxel_sampler = EllipsoidDoseSampler(
            c1_organ_dose_voxel_centres, self.c1_dose
        )

        # STEP 3 / KS2: registration disagreement defines an ellipsoid centred
        # on the KS1 weighted C1 position; sample eligible C1 dose.
        ks2_doses_c2, ks2_radii_mm, ks2_covered_c1_voxels, ks2_kernel_has_overlap, ks2_diagnostics = self._calculate_ks2(
            dir_predicted_c1_points,
            ks1_c1_centres,
            ks1_weights,
            ks1_centres_inside_c1_organ,
            ks1_doses_c2,
            c1_organ_dose_voxel_sampler,
            c1_organ_dose_values,
        )
        c2_doses_by_stage["KS2"] = ks2_doses_c2
        kernel_radii_by_stage["KS2"] = ks2_radii_mm
        c1_voxel_coverage_by_stage["KS2"] = float(ks2_covered_c1_voxels.mean())
        diagnostics.update(ks2_diagnostics)
        if up_to_stage == "KS2":
            return self._finish(organ_name, c2_organ_mask, c2_doses_by_stage, kernel_radii_by_stage,
                                c1_voxel_coverage_by_stage, ks4_coverage_history, diagnostics,
                                dir1_dose_c2_full)

        # STEP 4 / KS3: expand ellipsoids that missed all C1 organ voxels.
        ks3_doses_c2, ks3_radii_mm, ks3_covered_c1_voxels, ks3_diagnostics = self._calculate_ks3(
            organ_name,
            ks1_c1_centres,
            ks2_doses_c2,
            ks2_radii_mm,
            ks2_covered_c1_voxels,
            ks2_kernel_has_overlap,
            c1_organ_dose_voxel_sampler,
            c1_organ_dose_values,
        )
        c2_doses_by_stage["KS3"] = ks3_doses_c2
        kernel_radii_by_stage["KS3"] = ks3_radii_mm
        c1_voxel_coverage_by_stage["KS3"] = float(ks3_covered_c1_voxels.mean())
        diagnostics.update(ks3_diagnostics)
        if up_to_stage == "KS3":
            return self._finish(organ_name, c2_organ_mask, c2_doses_by_stage, kernel_radii_by_stage,
                                c1_voxel_coverage_by_stage, ks4_coverage_history, diagnostics,
                                dir1_dose_c2_full)

        # STEP 5 / KS4: selectively expand kernels to cover >99% of eligible
        # C1 organ dose voxels (or stop at the configured round limit).
        ks4_doses_c2, ks4_radii_mm, ks4_covered_c1_voxels, ks4_coverage_history, ks4_expansion_rounds = self._calculate_ks4(
            ks1_c1_centres,
            c1_organ_dose_voxel_centres,
            ks3_doses_c2,
            ks3_radii_mm,
            ks3_covered_c1_voxels,
            c1_organ_dose_voxel_sampler,
            c1_organ_dose_values,
        )
        c2_doses_by_stage["KS4"] = ks4_doses_c2
        kernel_radii_by_stage["KS4"] = ks4_radii_mm
        c1_voxel_coverage_by_stage["KS4"] = float(ks4_covered_c1_voxels.mean())
        diagnostics["KS4 rounds"] = ks4_expansion_rounds
        diagnostics["KS4 reached >99%"] = bool(c1_voxel_coverage_by_stage["KS4"] > 0.99)

        # Each stage takes the maximum with the previous stage's dose.
        # Check that a future refactor never accidentally loses that rule.
        for previous_stage, current_stage in zip(("Baseline",) + STAGES[:-1], STAGES):
            if not np.all(
                c2_doses_by_stage[current_stage] >= c2_doses_by_stage[previous_stage] - 1e-5
            ):
                raise RuntimeError(f"{organ_name}: {current_stage} is below preceding ROAD dose")

        return self._finish(organ_name, c2_organ_mask, c2_doses_by_stage, kernel_radii_by_stage,
                            c1_voxel_coverage_by_stage, ks4_coverage_history, diagnostics,
                            dir1_dose_c2_full)

    def _calculate_ks1(
        self,
        dir_predicted_c1_points: np.ndarray,
        c1_organ_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """KS1: find weighted C1 centres and sample C1 dose.

        ``dir_predicted_c1_points`` has shape (M, N, 3): M DIRs predict a C1
        position for each of N C2 organ voxels. Registrations farther
        from the unweighted mean are given less weight. Interpolate C1
        dose at the resulting centre (the mask decides whether to use it).
        The conventional first-DIR dose floor is applied afterwards, in
        ``_run_contour()``, so this method follows KS1's geometric sequence.
        Uses trilinear interpolation to estimate C1 dose at weighted average position

        Returns
        -------
        ks1_sampled_c1_doses : (N,) array
            Interpolated C1 dose at every centre, before applying the
            C1-organ mask or conventional mapped dose floor.
        ks1_c1_centres : (N, 3) array
            Weighted consensus positions in C1 physical XYZ millimetres.
        ks1_weights : (M, N) array
            Weight of each registration's prediction at each C2 voxel.
        ks1_centres_inside_c1_organ : (N,) bool array
            Whether each consensus position falls inside the C1 organ.
        """
        # Use the same weighting formula as the original ROAD paper.
        # First find a reference position so we can judge which predictions disagree most.
        # Average out the three DIR predictions for each C2 voxel to get a mean position in C1
        unweighted_mean = dir_predicted_c1_points.mean(axis=0) 

        #NB linalg.norm returns the Euclidean distance between each predicted point and the mean point for each C2 voxel.
        distances_from_mean = np.linalg.norm(
            dir_predicted_c1_points - unweighted_mean[None, :, :], axis=2
        ) 

        #reminded of KS1 procedure:
        # wi=1/(1+di) where di is distance from mean for each dir
        # Wi, the normalized sum, is qi divided by all weights, so Wi=wi/(w1+w2+w3)
        # the predicted KS1 point is then W1*r1+W2*r2+W3*r3 where r1,r2,r3 are the predicted points for each dir
        # Alternately you can do w1r1+w2r2+w3r3 and then divide by the sum of weights, which is what we do here.

        ks1_weights = 1.0 / (1.0 + distances_from_mean)
        weight_sums = ks1_weights.sum(axis=0)
        
        # Multiply each DIR's predicted XYZ position by its weight.
        # NB the addition of None axis is just for numpy broadcastingm else numpy would raise an error about mismatched shapes
        weighted_c1_points = ks1_weights[:, :, None] * dir_predicted_c1_points 
        # Add the weighted positions across all DIRs for each C2 voxel.
        weighted_c1_point_sums = weighted_c1_points.sum(axis=0)

        # Divide by the total DIR weight to obtain the KS1 position in C1.
        ks1_c1_centres = weighted_c1_point_sums / weight_sums[:, None]

        # Is each consensus point inside the C1 organ? The image
        # origin is the physical position of voxel index (0, 0, 0); converting
        # to image indices accounts for it automatically.
        # Round fractional image indices to the nearest voxel for the binary mask test.
        nearest_c1_voxel_indices = np.rint(
            _continuous_indices(self.c1_dose, ks1_c1_centres)
        ).astype(int)
        c1_dose_size = np.asarray(self.c1_dose.GetSize())

        # create a boolean array that is True if the nearest_c1_voxel_indices are within the bounds of the c1_dose_size
        in_bounds = (
            (nearest_c1_voxel_indices >= 0) & (nearest_c1_voxel_indices < c1_dose_size)
        ).all(axis=1)

        #create an array filles with False values
        ks1_centres_inside_c1_organ = np.zeros(len(ks1_c1_centres), dtype=bool)

        # Only check the mask for centres that are within the bounds of the C1 dose image. This avoids indexing errors.
        valid_nearest_c1_voxel_indices = nearest_c1_voxel_indices[in_bounds]

        #set the ks1_centres_inside_c1_organ array to True for centres that are inside the C1 organ mask.
        #NB note that the c1_organ_mask is indexed in ZYX order as it is a numpy array
        #sitk images are indexed in XYZ order, so when we convert to numpy array, the order of the axes is reversed
        # so we need to reverse the order of the indices when indexing into it.
        ks1_centres_inside_c1_organ[in_bounds] = c1_organ_mask[
            valid_nearest_c1_voxel_indices[:, 2],
            valid_nearest_c1_voxel_indices[:, 1],
            valid_nearest_c1_voxel_indices[:, 0],
        ]

        # Interpolate dose at each centre. SimpleITK geometry uses XYZ, but
        # scipy.ndimage.map_coordinates indexes arrays in NumPy ZYX order.
        centre_indices_xyz = _continuous_indices(self.c1_dose, ks1_c1_centres)
        # Interpolate between dose-voxel centres rather than rounding dose to a voxel.
        ks1_sampled_c1_doses = map_coordinates(
            self._c1_dose_array,
            [centre_indices_xyz[:, 2], centre_indices_xyz[:, 1], centre_indices_xyz[:, 0]],
            order=1,
            mode="constant",
            cval=0.0,
        )
        # Return sampled dose and mask separately: _run_contour compares it
        # with conventional mapping only AFTER these KS1 steps are complete.
        return ks1_sampled_c1_doses, ks1_c1_centres, ks1_weights, ks1_centres_inside_c1_organ

    def _calculate_ks2(
        self,
        dir_predicted_c1_points: np.ndarray,
        ks1_c1_centres: np.ndarray,
        ks1_weights: np.ndarray,
        ks1_centres_inside_c1_organ: np.ndarray,
        ks1_doses_c2: np.ndarray,
        c1_organ_dose_voxel_sampler: EllipsoidDoseSampler,
        c1_organ_dose_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
        """KS2: build ellipsoids and use the maximum dose they intersect.

        The ellipsoid's XYZ radii are the corrected weighted standard
        deviations of the registration predictions. The sampler includes a
        C1 dose voxel if *any part of its box* intersects the kernel.
        The separate centre-only check is retained for notebook diagnostics.

        Returns
        -------
        ks2_doses_c2 : (N,) array
            Dose in Gy (at least KS1 dose).
        ks2_radii_mm : (N, 3) array
            Ellipsoid radii along physical XYZ axes, in mm.
        ks2_covered_c1_voxels : (N_C1,) bool array
            Boolean coverage flags for eligible C1 organ dose voxels.
        ks2_kernel_has_overlap : (N_C2,) bool array
            True for each C2 kernel that intersected at least one eligible
            C1 organ dose voxel in KS2. KS3 uses these flags to skip kernels
            that do not need expanding, without saving all intersected voxel IDs.
        diagnostics : dict
            Original KS2 hit counts, for comparison with the old notebook.
        """
        # ESSENTIAL KS2 GEOMETRY: disagreement between the DIR predictions
        # determines the ellipsoid's three XYZ radii for each C2 organ voxel.
        number_of_transforms = dir_predicted_c1_points.shape[0]
        weight_sums = ks1_weights.sum(axis=0)

        #For each DIR, subtract the x, y, and z coordinates of the KS1 centre from 
        # the predicted C1 points, square the differences, 
        # and multiply by the corresponding weights. 
        # Then sum these weighted squared differences across all DIRs to 
        # get the weighted squared position differences for each C2 voxel.
        squared_dir_position_differences = (
            dir_predicted_c1_points - ks1_c1_centres[None, :, :]
        ) ** 2
        weighted_squared_position_differences = (
            ks1_weights[:, :, None] * squared_dir_position_differences
        ).sum(axis=0)

        # Normalize the weighted squared position difference by (M-1)/M where M=# of registrations
        # and then take the square root. This becomes the radius of the kernel in x, y, and z
        ks2_radii_mm = np.sqrt(
            weighted_squared_position_differences
            / (((number_of_transforms - 1) / number_of_transforms) * weight_sums[:, None])
        )

        # ESSENTIAL KS2 DOSE: start with KS1 doses so KS2 cannot reduce them.
        ks2_doses_c2 = ks1_doses_c2.copy()

        # ESSENTIAL C1 COVERAGE TRACKING (used by KS4): one flag per eligible
        # C1 organ dose voxel, initially False (not yet covered).
        ks2_covered_c1_voxels = np.zeros(len(c1_organ_dose_values), dtype=bool)

        # Record approximate KS1 coverage before adding KS2's ellipsoid hits.
        # KS1 interpolated the dose at each valid centre, so there was no
        # single sampled voxel. Mark its nearest eligible C1 organ voxel as
        # covered for the later KS4 coverage calculation; NOT for dose lookup.
        for ks1_c1_centre in ks1_c1_centres[ks1_centres_inside_c1_organ]:
            # KD-tree returns (distance, organ-only voxel ID); distance is unused.
            _, nearest_c1_organ_voxel_id = (
                c1_organ_dose_voxel_sampler.c1_dose_voxel_kd_tree.query(
                    ks1_c1_centre
                )
            )
            ks2_covered_c1_voxels[int(nearest_c1_organ_voxel_id)] = True

        # DIAGNOSTICS ONLY: count ellipsoids (not C1 dose voxels) to compare
        # voxel-centre sampling with the actual voxel-volume intersection method.
        # These counters do NOT determine KS2 dose, coverage or KS3 expansions.
        # Kernels containing at least one C1 organ dose voxel centre.
        centre_only_kernel_hits = 0
        # Kernels intersecting at least one C1 organ dose voxel volume.
        voxel_volume_kernel_hits = 0
        # Inside-C1 KS1 centres whose kernels missed voxel centres but hit volumes.
        kernels_recovered_by_voxel_overlap = 0
        # Inside-C1 KS1 centres whose kernels missed every voxel centre.
        inside_c1_without_voxel_centre_hit = 0

        # Keep one Boolean per C2 kernel so KS3 can skip kernels that already
        # intersected C1 voxels without saving all the overlapping voxel IDs.
        ks2_kernel_has_overlap = np.zeros(len(ks1_c1_centres), dtype=bool)

        # ESSENTIAL KS2 LOOP: process one ellipsoid per C2 organ voxel.
        # zip() pairs the voxel's KS1 C1 centre with its XYZ ellipsoid radii;
        # enumerate() supplies the matching C2 voxel index for dose assignment.
        for c2_voxel_index, (ks1_c1_centre, ks2_kernel_radii_mm) in enumerate(
            zip(ks1_c1_centres, ks2_radii_mm)
        ):
            # DIAGNOSTICS ONLY: would this ellipsoid contain a C1 voxel centre?
            # This result is never used to calculate dose or record coverage.
            has_voxel_centre_inside_kernel = len(
                c1_organ_dose_voxel_sampler.find_voxel_centres_inside_kernel(
                    ks1_c1_centre, ks2_kernel_radii_mm
                )
            ) > 0

            # ESSENTIAL KS2 SAMPLING: identify every eligible C1 organ dose
            # voxel whose 3D volume intersects this ellipsoid. The returned IDs
            # will be used for both dose calculation and C1 coverage tracking.
            overlapping_c1_organ_voxel_ids = (
                c1_organ_dose_voxel_sampler.find_voxels_intersecting_kernel(
                    ks1_c1_centre, ks2_kernel_radii_mm
                )
            )

            # ESSENTIAL: only an ellipsoid intersecting eligible voxels can
            # contribute new dose and coverage. Also reused by diagnostics.
            # has_voxel_volume_overlap is only true if there are some organ dose voxels that have volume overlap with the ellipsoid
            has_voxel_volume_overlap = len(overlapping_c1_organ_voxel_ids) > 0
            ks2_kernel_has_overlap[c2_voxel_index] = has_voxel_volume_overlap

            # DIAGNOSTICS ONLY: update the comparison counters. These values
            # are reported at the end, but do not change any dose calculations.
            centre_only_kernel_hits += int(has_voxel_centre_inside_kernel)
            voxel_volume_kernel_hits += int(has_voxel_volume_overlap)
            inside_c1_without_voxel_centre_hit += int(
                ks1_centres_inside_c1_organ[c2_voxel_index]
                and not has_voxel_centre_inside_kernel
            )
            kernels_recovered_by_voxel_overlap += int(
                ks1_centres_inside_c1_organ[c2_voxel_index]
                and not has_voxel_centre_inside_kernel
                and has_voxel_volume_overlap
            )

            # ESSENTIAL KS2 RESULT: mark intersected C1 organ voxels as covered
            # (for KS4), then assign the greater of the existing KS1 dose and
            # the maximum C1 organ dose among all intersected voxels.
            if has_voxel_volume_overlap:
                ks2_covered_c1_voxels[overlapping_c1_organ_voxel_ids] = True #update all sampled voxels to True
                
                #crucial line here, set the dose at the c2 voxel index we are 
                #looping through to the max between the ks2_doses_c2[c2_voxel_index] 
                # or the maximum of voxels found to be within the ellipsoid 
                ks2_doses_c2[c2_voxel_index] = max(
                    ks2_doses_c2[c2_voxel_index],
                    float(c1_organ_dose_values[overlapping_c1_organ_voxel_ids].max()),
                )

        # DIAGNOSTICS ONLY: report comparison counts. The final derived count
        # indicates how many kernels had no KS2 volume overlap. KS3 uses
        # the saved per-kernel Boolean flags, not these diagnostic counters.
        diagnostics = {
            "KS2 centre-only hits": centre_only_kernel_hits,
            "KS2 voxel-volume hits": voxel_volume_kernel_hits,
            "KS2 inside-C1 centres missed by centre-only": inside_c1_without_voxel_centre_hit,
            "KS2 recovered by overlap": kernels_recovered_by_voxel_overlap,
            "KS2 kernels requiring KS3": len(ks1_c1_centres) - voxel_volume_kernel_hits,
        }
        return ks2_doses_c2, ks2_radii_mm, ks2_covered_c1_voxels, ks2_kernel_has_overlap, diagnostics

    def _calculate_ks3(
        self,
        organ_name: str,
        ks1_c1_centres: np.ndarray,
        ks2_doses_c2: np.ndarray,
        ks2_radii_mm: np.ndarray,
        ks2_covered_c1_voxels: np.ndarray,
        ks2_kernel_has_overlap: np.ndarray,
        c1_organ_dose_voxel_sampler: EllipsoidDoseSampler,
        c1_organ_dose_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
        """KS3: expand only kernels that missed every C1 organ voxel.

        Every failed ellipsoid grows by ``expansion_mm`` along each radius,
        up to ``max_ks3_steps`` times, until it touches a C1 organ
        dose voxel. Kernels that already hit a voxel keep their original size.
        Each C2 dose remains at least the KS2 value.

        One kernel is associated with each C2 organ voxel. Its centre is the
        weighted KS1 position in C1, and its initial radii come from KS2.
        We reuse the per-kernel overlap flags already found by KS2.
        Only kernels with no intersecting eligible C1 organ dose voxels are
        enlarged and tested again after each expansion.

        Parameters
        ----------
        organ_name : str
            Organ being processed (e.g. "Cord"). Included in the error
            message if a kernel still misses the C1 organ after all expansions.
        ks1_c1_centres : np.ndarray, shape (N_C2, 3)
            Weighted KS1 positions in physical C1 XYZ millimetres. These are
            the centres of the KS3 ellipsoids and are NOT moved by KS3.
        ks2_doses_c2 : np.ndarray, shape (N_C2,)
            KS2 mapped C1 doses (Gy), one for each C2 organ voxel. These
            provide the starting dose and minimum dose for KS3.
        ks2_radii_mm : np.ndarray, shape (N_C2, 3)
            KS2 ellipsoid radii in physical XYZ millimetres for each C2
            organ voxel. KS3 starts with these radii and enlarges them only
            when that kernel misses every eligible C1 organ dose voxel.
        ks2_covered_c1_voxels : np.ndarray, shape (N_C1,), dtype bool
            Flags identifying C1 organ dose voxels already covered by KS1/KS2.
            KS3 preserves these flags and marks any additional touched voxels.
        ks2_kernel_has_overlap : np.ndarray, shape (N_C2,), dtype bool
            True for kernels already overlapping eligible C1 organ dose voxels
            in KS2. Such kernels have already contributed dose and coverage,
            so KS3 can skip them without repeating the intersection search.
        c1_organ_dose_voxel_sampler : EllipsoidDoseSampler
            Finds eligible C1 organ dose voxels whose physical 3D boxes
            intersect an ellipsoid. Its returned IDs index the organ-only
            arrays, not the full C1 dose grid.
        c1_organ_dose_values : np.ndarray, shape (N_C1,)
            Original C1 organ dose values (Gy), in the same order as the
            voxel centres used to build the sampler.

        Returns
        -------
        ks3_doses_c2 : np.ndarray, shape (N_C2,)
            Updated mapped C1 doses (Gy) for the C2 organ voxels. Each value
            is the greater of its KS2 dose and the maximum C1 organ dose
            sampled by the final KS3 ellipsoid.
        ks3_radii_mm : np.ndarray, shape (N_C2, 3)
            Final ellipsoid radii in physical XYZ millimetres. Unexpanded
            kernels retain their KS2 radii.
        ks3_covered_c1_voxels : np.ndarray, shape (N_C1,), dtype bool
            Updated C1 organ dose-voxel coverage flags, including KS2
            coverage and all voxels touched by KS3 ellipsoids.
        diagnostics : dict[str, object]
            "KS3 expanded kernels": number of C2 kernels enlarged at least
            once; "KS3 maximum expansion steps": largest number of expansion
            steps required by any individual kernel.

        Raises
        ------
        RuntimeError
            If any ellipsoid still misses every eligible C1 organ dose voxel
            after ``max_ks3_steps`` expansions.
        """
        # Start from independent copies so KS3 can change dose, radii and
        # C1 coverage without modifying the stored KS2 results.
        ks3_doses_c2 = ks2_doses_c2.copy()
        ks3_radii_mm = ks2_radii_mm.copy()
        ks3_covered_c1_voxels = ks2_covered_c1_voxels.copy()

        # One counter per C2 organ voxel: how many times its kernel was enlarged.
        ks3_expansion_steps = np.zeros(len(ks1_c1_centres), dtype=int)

        # Visit every C2 organ voxel and check its saved KS2 overlap flag.
        # Kernels with overlaps are already accounted for in copied KS2 doses
        # and coverage, so only initially empty kernels need processing.
        for c2_voxel_index, ks1_c1_centre in enumerate(ks1_c1_centres):
            if ks2_kernel_has_overlap[c2_voxel_index]:
                continue

            # No C1 voxel IDs were saved, so start with an empty array.
            # The first intersection search occurs after expanding the kernel.
            overlapping_c1_organ_voxel_ids = np.empty(0, dtype=int)

            # A missing overlap means this kernel never reached the C1 organ.
            # Only a kernel with no overlapping C1 organ voxels enters this loop.
            # Add expansion_mm to EACH of its three radii, keeping the centre fixed,
            # then check again. Stop when there is an overlap or the step limit is hit.
            while (
                not len(overlapping_c1_organ_voxel_ids)
                and ks3_expansion_steps[c2_voxel_index] < self.max_ks3_steps
            ):
                ks3_radii_mm[c2_voxel_index] += self.expansion_mm
                ks3_expansion_steps[c2_voxel_index] += 1
                overlapping_c1_organ_voxel_ids = (
                    c1_organ_dose_voxel_sampler.find_voxels_intersecting_kernel(
                        ks1_c1_centre, ks3_radii_mm[c2_voxel_index]
                    )
                )

            # If even the maximum allowed expansion found nothing, KS3 cannot
            # assign an organ dose from this kernel and stops with an error.
            if not len(overlapping_c1_organ_voxel_ids):
                raise RuntimeError(
                    f"{organ_name}: KS3 could not reach C1 organ for voxel {c2_voxel_index}"
                )

            # Mark every intersected C1 organ dose voxel as covered, even if
            # other kernels have already covered it. This supports KS4 later.
            ks3_covered_c1_voxels[overlapping_c1_organ_voxel_ids] = True

            # Assign this C2 organ voxel the larger of its existing KS2 dose
            # or the highest original C1 dose among intersected voxel volumes.
            ks3_doses_c2[c2_voxel_index] = max(
                ks3_doses_c2[c2_voxel_index],
                float(c1_organ_dose_values[overlapping_c1_organ_voxel_ids].max()),
            )

        # Summarise how many kernels needed expanding and the most expansions
        # any single kernel required. A kernel with zero steps was unchanged.
        diagnostics = {
            "KS3 expanded kernels": int(np.count_nonzero(ks3_expansion_steps)),
            "KS3 maximum expansion steps": int(ks3_expansion_steps.max()),
        }
        return ks3_doses_c2, ks3_radii_mm, ks3_covered_c1_voxels, diagnostics

    def _calculate_ks4(
        self,
        ks1_c1_centres: np.ndarray,
        c1_organ_dose_voxel_centres: np.ndarray,
        ks3_doses_c2: np.ndarray,
        ks3_radii_mm: np.ndarray,
        ks3_covered_c1_voxels: np.ndarray,
        c1_organ_dose_voxel_sampler: EllipsoidDoseSampler,
        c1_organ_dose_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], list[dict[str, object]]]:
        """KS4: selectively enlarge ellipsoids to cover >99% of C1 organ voxels.

        KS3 ensures that every C2 kernel intersects at least one eligible C1
        organ dose voxel, but this does not guarantee that the kernels collectively
        cover the C1 organ. KS4 tries to improve that coverage by expanding
        selected kernels while preserving their KS1 centres and existing doses.

        Each round identifies C1 organ dose voxels not yet marked as covered.
        It selects the C2 kernels with centres nearest to those uncovered voxels,
        expanding a proportion of kernels based on the fraction still uncovered.
        Each selected kernel gains ``expansion_mm`` on EACH of its X/Y/Z radii;
        intersected C1 voxels are marked as covered and their maximum dose is
        compared with the existing dose at the corresponding C2 organ voxel.

        The process stops when C1 voxel coverage is strictly greater than 99%,
        or when ``max_ks4_rounds`` have been completed. The target is not
        guaranteed to be reached; check the returned coverage history.

        Parameters
        ----------
        ks1_c1_centres : np.ndarray, shape (N_C2, 3)
            KS1 weighted consensus positions in C1 physical XYZ millimetres,
            one centre for each C2 organ voxel. Kernel centres stay fixed in KS4.
        c1_organ_dose_voxel_centres : np.ndarray, shape (N_C1, 3)
            Physical XYZ centres (mm) of the eligible C1 organ dose voxels.
            Their order matches ``c1_organ_dose_values`` and the coverage flags.
        ks3_doses_c2 : np.ndarray, shape (N_C2,)
            C1 doses (Gy) already assigned to C2 organ voxels by KS3.
            KS4 starts from a copy and never reduces these dose values.
        ks3_radii_mm : np.ndarray, shape (N_C2, 3)
            KS3 ellipsoid radii along physical X, Y and Z (mm), one set per
            C2 organ voxel. Selected radii are enlarged, not the centres moved.
        ks3_covered_c1_voxels : np.ndarray, shape (N_C1,), dtype bool
            Flags indicating eligible C1 organ dose voxels already considered
            covered by KS1–KS3, including KS1's nearest-voxel approximation.
            KS4 uses these flags to identify which C1 voxels remain uncovered.
        c1_organ_dose_voxel_sampler : EllipsoidDoseSampler
            Finds eligible C1 organ dose voxel volumes intersecting an ellipsoid.
            Returned voxel IDs index the organ-only centre/dose arrays.
        c1_organ_dose_values : np.ndarray, shape (N_C1,)
            Original C1 organ dose values (Gy), ordered to match the eligible
            C1 voxel centres and the sampler's returned voxel IDs.

        Returns
        -------
        ks4_doses_c2 : np.ndarray, shape (N_C2,)
            Updated mapped C1 dose values (Gy) for C2 organ voxels. For each
            expanded kernel, the result is the greater of its existing dose
            and the highest C1 organ dose among newly intersected voxel volumes.
        ks4_radii_mm : np.ndarray, shape (N_C2, 3)
            Final ellipsoid radii in physical XYZ millimetres. Kernels not
            selected for expansion retain their previous radii.
        ks4_covered_c1_voxels : np.ndarray, shape (N_C1,), dtype bool
            Final eligible C1 organ dose-voxel coverage flags, including those
            covered in previous stages and by expanded KS4 kernels.
        ks4_coverage_history : list[float]
            Fraction of eligible C1 organ dose voxels covered at the start of
            KS4 and after each completed expansion round, in the range 0–1.
        ks4_expansion_rounds : list[dict[str, object]]
            One record per completed round, with keys ``"round"`` (round number),
            ``"expanded_kernels"`` (number selected that round), and
            ``"coverage"`` (fraction of eligible C1 voxels covered afterward).
        """
        ks4_doses_c2 = ks3_doses_c2.copy()
        ks4_radii_mm = ks3_radii_mm.copy()
        ks4_covered_c1_voxels = ks3_covered_c1_voxels.copy()
        ks4_coverage_history = [float(ks4_covered_c1_voxels.mean())]
        ks4_expansion_rounds: list[dict[str, object]] = []

        for round_number in range(1, self.max_ks4_rounds + 1):

            #if 99% of c1 organ voxels are covered, can stop here
            if ks4_covered_c1_voxels.mean() > 0.99: # for a boolean array, mean is the same as % true
                break

            #get the c1 dose voxels that aren't (~) covered by the kernel
            uncovered_c1_dose_voxel_centres = c1_organ_dose_voxel_centres[
                ~ks4_covered_c1_voxels
            ]

            # Expand a fraction of C2 kernels proportional to the C1 voxels still missed.
            # E.g. if 10% of C1 OAR dose voxels remain uncovered, select the 10% of
            # all C2 kernels closest to those uncovered voxels and expand them.

            uncovered_c1_voxel_fraction = (
                len(uncovered_c1_dose_voxel_centres)
                / len(c1_organ_dose_voxel_centres)
            )


            # Prioritise kernels closest to C1 voxels that are not covered yet.
            # this is a cdktree using the point cloud of uncovered c1_dose_voxel centers. 
            # so we get the distances from all input points, which are the ks1_c1_centers and this point cloud
            distances_to_uncovered_c1_voxels, _ = cKDTree(
                uncovered_c1_dose_voxel_centres
            ).query(ks1_c1_centres)

            #determine number of kernels to expand
            number_of_kernels_to_expand = int(
                np.ceil(uncovered_c1_voxel_fraction * len(ks1_c1_centres)) #take the fraction to expand, multiply by number of kernels, round up (ceil) to nearest interget, 
                )

            # A stable sort makes tied distances select kernels reproducibly.
            #np.argsort(distances_to_uncovered_c1_voxel) will return the indices 
            # that would sort distances_to_uncovered_c1_voxel. 
            # And we take the first number_of_kernels_to_expand of these indices
            # and so we get the selected kernel indices
            selected_kernel_indices = np.argsort(
                distances_to_uncovered_c1_voxels, kind="stable"
            )[:number_of_kernels_to_expand]



            #loop over all selected kernels
            for kernel_index in selected_kernel_indices:
                ks4_radii_mm[kernel_index] += self.expansion_mm #expand the kernel
                overlapping_c1_organ_voxel_ids = (
                    c1_organ_dose_voxel_sampler.find_voxels_intersecting_kernel(
                        ks1_c1_centres[kernel_index], ks4_radii_mm[kernel_index]
                    ) #get all voxels in this new expanded kernel
                )
                if len(overlapping_c1_organ_voxel_ids): #if there are any voxels in the expanded kernel
                    ks4_covered_c1_voxels[overlapping_c1_organ_voxel_ids] = True #change the sampling status of those voxels to covered
                    ks4_doses_c2[kernel_index] = max(
                        ks4_doses_c2[kernel_index],
                        float(c1_organ_dose_values[overlapping_c1_organ_voxel_ids].max()),
                    ) #we only update ks4_doses_c2[kernel_index] if the value found in the new ellipsoid is higher than the old one

            ks4_coverage_history.append(float(ks4_covered_c1_voxels.mean()))
            ks4_expansion_rounds.append({
                "round": round_number,
                "expanded_kernels": number_of_kernels_to_expand,
                "coverage": ks4_coverage_history[-1],
            })

        return ks4_doses_c2, ks4_radii_mm, ks4_covered_c1_voxels, ks4_coverage_history, ks4_expansion_rounds

    def _finish(
        self,
        organ_name: str,
        c2_organ_mask: np.ndarray,
        c2_doses_by_stage: dict[str, np.ndarray],
        kernel_radii_by_stage: dict[str, np.ndarray],
        c1_voxel_coverage_by_stage: dict[str, float],
        ks4_coverage_history: list[float],
        diagnostics: dict[str, object],
        dir1_dose_c2_full: np.ndarray,
    ) -> ROADContourResult:
        """Package the conventional dose and every completed ROAD stage.

        The stage dictionaries contain only stages already calculated, in
        order. For example, stopping at KS2 includes Baseline, KS1 and KS2.

        Parameters
        ----------
        organ_name : str
            Organ name from ``run(contours={...})``.
        c2_organ_mask : np.ndarray, shape (Z,Y,X)
            Boolean C2 organ mask, aligned with ``c2_grid``.
        c2_doses_by_stage : dict[str, np.ndarray]
            All stage dose arrays calculated so far, each with shape (N_C2,).
        kernel_radii_by_stage : dict[str, np.ndarray]
            Calculated ellipsoid radii for stages KS2–KS4, shape (N_C2,3).
        c1_voxel_coverage_by_stage : dict[str, float]
            C1 organ-voxel coverage for calculated stages KS2–KS4.
        ks4_coverage_history : list[float]
            Coverage after initial KS3 and successive KS4 rounds; empty when
            KS4 was not calculated.
        diagnostics : dict[str, object]
            Extra counters and sampling diagnostics.
        dir1_dose_c2_full : np.ndarray, shape (Z,Y,X)
            Full-grid C1 dose on C2 using DIR1; retained outside the organ mask.

        Returns
        -------
        ROADContourResult
            Baseline plus all calculated stage doses, corresponding
            radii/coverage, and diagnostics.
        """
        return ROADContourResult(
            name=organ_name,
            c2_grid=self.c2_grid,
            dir1_dose_c2_full=dir1_dose_c2_full,
            c2_organ_mask=c2_organ_mask,
            doses=c2_doses_by_stage,
            radii=kernel_radii_by_stage,
            coverage=c1_voxel_coverage_by_stage,
            coverage_history=ks4_coverage_history,
            diagnostics=diagnostics,
        )

@dataclass
class ROADContourResult:
    """Store the ROAD output for **one** organ, including optional diagnostics.

    Users generally do not construct this class themselves. It is returned
    by :meth:`ROAD.run` and offers convenient image and CSV export methods.
    The ``@dataclass`` decorator generates its constructor and a readable
    representation automatically; ``field(default_factory=dict)`` gives each
    result its own independent diagnostics dictionary.

    All 1D dose and kernel arrays refer only to the C2 organ's
    voxels. Their order is the NumPy boolean-index order obtained from
    ``c2_organ_mask`` (also the order of ``np.argwhere(c2_organ_mask)``).

    Attributes
    ----------
    name : str
        Human-readable contour name, such as ``"Cord"``.
    c2_grid : sitk.Image
        The full C2 image grid whose geometry is used for exported images.
    dir1_dose_c2_full : np.ndarray, shape (Z, Y, X)
        Conventional mapped C1 dose *throughout* the C2
        grid. This is used to fill voxels outside the requested contour.
    c2_organ_mask : np.ndarray, shape (Z, Y, X), dtype bool
        C2 organ mask after resampling onto ``c2_grid``.
    doses : dict[str, np.ndarray]
        Stage name to the C1 dose values, in Gy, for *C2 organ*
        voxels only. Includes ``"Baseline"`` and every calculated stage
        from KS1 through the chosen ``up_to_stage``.
    radii : dict[str, np.ndarray]
        Stage name to ``(N,3)`` ellipsoid radii in X/Y/Z mm. Available for
        calculated stages KS2, KS3 and/or KS4, but not Baseline or KS1.
    coverage : dict[str, float]
        Fraction (0–1) of the eligible C1 organ dose voxels sampled by each
        calculated stage, for stages KS2 onward.
    coverage_history : list[float]
        C1 organ coverage at the start of KS4 and after each KS4
        round; empty if KS4 was not calculated.
    diagnostics : dict[str, object]
        Additional counts of eligible C1 and C2 voxels, overlap checks,
        KS3 expansions and KS4 rounds. Keys consistently describe the C1 and C2 datasets.
    """

    name: str
    c2_grid: sitk.Image
    dir1_dose_c2_full: np.ndarray
    c2_organ_mask: np.ndarray
    doses: dict[str, np.ndarray]
    radii: dict[str, np.ndarray]
    coverage: dict[str, float]
    coverage_history: list[float]
    diagnostics: dict[str, object] = field(default_factory=dict)

    def dose_image(self, stage: str = "KS4") -> sitk.Image:
        """Reconstruct a full C2-grid image of mapped C1 dose (Gy).

        ROAD changes the dose only in the requested organ. Outside that
        organ, this output retains the conventional DIR1 dose map. ROAD
        has not been calculated for other tissues.

        Parameters
        ----------
        stage : str, default "KS4"
            One of the keys in ``self.doses`` (including ``"Baseline"``).
            A stage that was not calculated raises ``KeyError``.

        Returns
        -------
        sitk.Image
            3D floating-point dose image with the exact physical geometry
            (size, spacing, origin, direction) of ``c2_grid``.
        """
        if stage not in self.doses:
            raise KeyError(f"Stage {stage!r} was not calculated: {list(self.doses)}")

        # ROAD replaces only the selected organ's voxels; elsewhere keep conventional DIR1 mapping.
        full_dose = self.dir1_dose_c2_full.copy()
        full_dose[self.c2_organ_mask] = self.doses[stage]
        image = sitk.GetImageFromArray(full_dose.astype(np.float32))
        image.CopyInformation(self.c2_grid)
        return image

    def kernel_image(self, stage: str = "KS4") -> sitk.Image:
        """Create a C2-grid image showing RMS ellipsoid radius (mm).

        The result is a *kernel size map*, NOT a displacement field or a
        registration-error map. It has values inside the selected organ
        and zero elsewhere.

        Parameters
        ----------
        stage : str, default "KS4"
            A calculated stage for which ellipsoid radii exist (KS2–KS4).

        Returns
        -------
        sitk.Image
            3D ``float32`` C2-grid image, pixel values in mm.

        Raises
        ------
        KeyError
            If the requested stage has no ellipsoid radii.
        """
        if stage not in self.radii:
            raise KeyError(f"Stage {stage!r} has no kernel radii")

        kernel_sizes = np.zeros(self.c2_organ_mask.shape, dtype=np.float32)
        kernel_sizes[self.c2_organ_mask] = _kernel_rms_radius(self.radii[stage])
        image = sitk.GetImageFromArray(kernel_sizes)
        image.CopyInformation(self.c2_grid)
        return image

    def summary(self) -> list[dict[str, object]]:
        """Return one simple summary row per reported dose stage.

        Returns
        -------
        list[dict[str, object]]
            Each row contains ``"Stage"``, mean mapped C1 dose
            (Gy), maximum mapped C1 dose (Gy), and median kernel
            RMS radius (mm). The radius is ``NaN`` for Baseline and KS1,
            because neither stage defines an ellipsoid.

        Notes
        -----
        These statistics cover the *C2 organ voxels only*; they are
        not a whole-image dose summary. Output is compatible with Pandas
        ``DataFrame(result.summary())`` without depending on Pandas.
        """
        rows: list[dict[str, object]] = []
        for stage, organ_doses in self.doses.items():
            median_radius = (
                float(np.median(_kernel_rms_radius(self.radii[stage])))
                if stage in self.radii
                else float("nan")
            )
            rows.append({
                "Stage": stage,
                "Mean C1 dose on C2 (Gy)": float(np.mean(organ_doses)),
                "Max C1 dose on C2 (Gy)": float(np.max(organ_doses)),
                "Median KM (mm)": median_radius,
            })
        return rows

    def save(self, output_dir: str | Path) -> None:
        """Save all calculated ROAD dose maps, kernel maps and a summary CSV.

        Parameters
        ----------
        output_dir : str or pathlib.Path
            Directory for the output files. Created if it does not exist.
            Existing files with the same names are **overwritten**.

        Files written
        -------------
        * ``<organ>_<stage>_c1_dose_on_c2.nii.gz``: mapped dose, Gy.
        * ``<organ>_<stage>_kernel_magnitude_mm.nii.gz``: RMS radius, mm,
          for stages defining ellipsoids (KS2–KS4).
        * ``<organ>_road_summary.csv``: one row per calculated dose stage.

        ``<organ>`` is a safe lowercase version of the result name. This
        keeps filenames readable and free from ambiguous course abbreviations.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Remove characters that would make awkward/unsafe filenames.
        safe_contour_name = re.sub(
            r"[^a-z0-9_-]+", "_", self.name.lower()
        ).strip("_")
        if not safe_contour_name:
            raise ValueError("Contour name cannot be blank")

        for stage in self.doses:
            sitk.WriteImage(
                self.dose_image(stage),
                str(output_path / f"{safe_contour_name}_{stage.lower()}_c1_dose_on_c2.nii.gz"),
            )
        for stage in self.radii:
            sitk.WriteImage(
                self.kernel_image(stage),
                str(output_path / f"{safe_contour_name}_{stage.lower()}_kernel_magnitude_mm.nii.gz"),
            )

        rows = self.summary()
        with (output_path / f"{safe_contour_name}_road_summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            csv_writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            csv_writer.writeheader()
            csv_writer.writerows(rows)

class EllipsoidDoseSampler:
    """Find C1 dose voxels whose *volumes* intersect a ROAD kernel.

    For each C2 organ voxel, ROAD creates an uncertainty ellipsoid in C1.
    This class finds which *C1 organ dose voxels* that ellipsoid touches.
    ROAD then looks up their doses and takes the maximum. This class returns
    voxel identifiers (indices); it does NOT calculate or modify dose.

    Why test voxel volumes rather than just their centres?
    ------------------------------------------------------
    Think of each dose voxel as a small 3D box. An ellipsoid can clip the
    corner of a box even when the box's centre lies outside the ellipsoid.
    Counting centres alone would miss that dose voxel and might cause KS3
    to expand an ellipsoid unnecessarily.

    The search has three parts:

    1. Use a KD-tree to find dose-voxel centres near the ellipsoid.
    2. Discard candidates too far away along X, Y or Z.
    3. Test whether the 3D voxel box actually intersects the ellipsoid.
       All dose-voxel boxes are axis-aligned in patient LPS coordinates.

    Only axis-aligned C1 RTDOSE grids are supported (as expected for the
    intended conventional CT-based EBRT workflow). Flips and 90-degree axis
    rotations/permutations are supported; oblique grids raise ValueError.
    This restriction applies to the dose grid, NOT the DIR transforms.

    Only C1 voxels already selected by the C1 organ mask are considered.
    Overlaps with dose voxels outside that mask are ignored. We do not
    calculate what fraction of a dose voxel is inside the anatomical organ.

    Parameters
    ----------
    c1_organ_dose_voxel_centres : np.ndarray, shape (N, 3)
        Physical centre positions of the N eligible C1 dose voxels,
        in ``(x,y,z)`` millimetres, one row per voxel.
    c1_dose_image : sitk.Image
        Original C1 dose image. Its spacing and orientation define
        the full physical size and shape of every eligible dose voxel.

    Attributes
    ----------
    c1_organ_dose_voxel_centres : np.ndarray, shape (N, 3)
        Eligible C1 organ dose-voxel centre positions in physical XYZ mm.
    c1_dose_voxel_kd_tree : scipy.spatial.cKDTree
        Spatial search tree over those centre positions. Used to reject
        distant voxels before performing more expensive overlap tests.
    voxel_half_widths_mm : np.ndarray, shape (3,)
        Half the voxel's width along physical patient X, Y and Z, in mm.
        Used to check voxel-volume overlap, NOT a vector magnitude.

    Notes
    -----
    If the result contains ID 7, it means the organ dose voxel at
    ``c1_organ_dose_voxel_centres[7]`` was touched,
    and ROAD can retrieve its dose from ``c1_organ_dose_values[7]``.
    The index is
    NOT a voxel (x, y, z) coordinate or an index into the full image.
    The two organ-only arrays must remain in the same order.
    """

    def __init__(
        self,
        c1_organ_dose_voxel_centres: np.ndarray,
        c1_dose_image: sitk.Image,
    ):
        """Prepare physical voxel geometry and a fast nearest-neighbour index.

        The input points are assumed to correspond to voxels of
        ``c1_dose_image``. At least one eligible C1 voxel is required.
        """
        self.c1_organ_dose_voxel_centres = np.asarray(c1_organ_dose_voxel_centres, dtype=float)
        if (
            self.c1_organ_dose_voxel_centres.ndim != 2
            or self.c1_organ_dose_voxel_centres.shape[1] != 3
            or not len(self.c1_organ_dose_voxel_centres)
        ):
            raise ValueError("C1 contour must contain at least one dose voxel")

        # Spatial index of eligible C1 dose-voxel centres. It quickly finds
        # nearby candidates, but does not itself check voxel-box overlap.
        # NB: a kdtree is a function constructed from a point cloud
        # Given an input point (with query method) it will tell you the
        # distance to a point in the point cloud closest to your input point. and also the index
        # e.g. distance, index = kd_tree.query(point)
        # Or if you use it to determine all points withinin a specific radius (e.g 5.0) around a given origin point,
        # indices = kd_tree.query_ball_point(point, r=5.0)
        # Useful for finding closest organ dose voxel center to an input kernel
        # Crucially, being nearby doesn't necessarily mean that the voxel intersects! 
        # That part is determined later
        self.c1_dose_voxel_kd_tree = cKDTree(self.c1_organ_dose_voxel_centres)

        # The direction matrix maps image voxel axes onto physical patient LPS
        # axes. Our CT-based workflow supports axis flips and 90-degree rotations,
        # but not oblique dose grids (which need more complicated voxel geometry).
        direction = np.asarray(c1_dose_image.GetDirection(), dtype=float).reshape(3, 3)
        spacing = np.asarray(c1_dose_image.GetSpacing(), dtype=float)

        # Axis-aligned direction matrices contain only 0, +1 and -1, with
        # exactly one nonzero entry in each row and column. Allow tiny
        # floating-point differences; reject genuine oblique orientations.
        rounded_direction = np.rint(direction)
        if (
            not np.allclose(direction, rounded_direction, atol=1e-6, rtol=0)
            or not np.all(np.abs(rounded_direction).sum(axis=0) == 1)
            or not np.all(np.abs(rounded_direction).sum(axis=1) == 1)
        ):
            raise ValueError(
                "ROAD requires an axis-aligned C1 dose grid; oblique RTDOSE "
                "orientations are not currently supported."
            )

        # Each physical dose voxel is a rectangular box. We only need its
        # HALF-WIDTH along patient X, Y and Z to test ellipsoid overlap.
        # For an axial image these are simply spacing / 2. If the image axes
        # are flipped or exchanged (e.g. a 90-degree rotation), abs(direction)
        # reorders the three half-spacings into physical LPS X/Y/Z order.
        # This is NOT a vector length or a sum of three edge magnitudes.
        self.voxel_half_widths_mm = np.abs(rounded_direction) @ (spacing / 2.0)

    def find_voxels_intersecting_kernel(
        self,
        kernel_centre_mm: np.ndarray,
        kernel_radii_mm: np.ndarray,
    ) -> np.ndarray:
        """Return eligible C1 dose voxels touched by a ROAD ellipsoid.

        This is the main voxel-sampling method used by KS2, KS3 and KS4.
        It identifies which eligible C1 dose-voxel *boxes* overlap the
        ellipsoid, even if their centres are outside it.

        To avoid checking every C1 organ voxel against every kernel, first
        select nearby candidates with a KD-tree, then use a cheap X/Y/Z
        bounding-box check. Finally test the actual ellipsoid-box overlap.
        The returned indices are used to select doses from ``c1_organ_dose_values``.

        There are three stages:
        1. KD-tree search: Find C1 organ dose voxels potentially close enough to intersect the ellipsoid.
        2. Axis-by-axis filtering: Remove voxels that are clearly too far away along X, Y or Z.
        3. Actual intersection test: Determine which remaining voxel volumes really intersect the ellipsoid.

        First two stages are there purely for computational efficiency
            
        Parameters
        ----------
        kernel_centre_mm : array-like, shape (3,)
            Kernel centre in physical ``(x,y,z)`` millimetres.
        kernel_radii_mm : array-like, shape (3,)
            Ellipsoid semi-axis lengths (radii) in physical X/Y/Z mm. Zero
            radii are permitted; internally they are replaced by 1e-6 mm to
            avoid division by zero. Negative values are not permitted.

        Returns
        -------
        np.ndarray, dtype int
            IDs (row indices) in ``c1_organ_dose_voxel_centres`` for all
            intersected eligible C1 organ dose voxels. An empty array
            means no eligible voxel was reached.

        Examples
        --------
        If a 2.5 mm wide voxel is centred at x=0 and the ellipsoid extends
        from x=1.1 to x=2.1 mm, the voxel overlaps (its edge is at x=1.25)
        even though its centre is outside the ellipsoid.
        """
        kernel_centre = np.asarray(kernel_centre_mm, dtype=float)
        kernel_radii = np.asarray(kernel_radii_mm, dtype=float)
        if kernel_centre.shape != (3,) or kernel_radii.shape != (3,):
            raise ValueError("Kernel centre and radii must each have shape (3,)")
        if not (np.isfinite(kernel_centre).all() and np.isfinite(kernel_radii).all()):
            raise ValueError("Kernel centre/radii must be finite")
        if np.any(kernel_radii < 0):
            raise ValueError("Kernel radii cannot be negative")

        # A radius of zero would cause division by zero in the overlap test.
        # Use an almost-point-sized radius instead (1e-6 mm).
        kernel_radii = np.maximum(kernel_radii, 1e-6)

        # First pass: find all voxel centres within a deliberately enlarged
        # search sphere. Include voxel half-widths so we don't miss voxels
        # whose edges intersect the ellipsoid but whose centres lie outside it.
        # This may include extra voxels, which are filtered out later.
        search_radius = float(
            np.linalg.norm(kernel_radii + self.voxel_half_widths_mm)
        ) + 1e-9

        #candidate_c1_organ_voxel_ids will return every voxel that is within the search radius for
        #the given ellipsoid center + the voxel half width + the kernel radius
        candidate_c1_organ_voxel_ids = np.asarray(
            self.c1_dose_voxel_kd_tree.query_ball_point(kernel_centre, search_radius),
            dtype=int,
        )

        #early exit if the kd tree hasn't found any candidate voxels, likely an error!
        if not len(candidate_c1_organ_voxel_ids):
            return candidate_c1_organ_voxel_ids

        # Second pass: measure candidate-centre offsets from the kernel centre.
        # Reject boxes too far away on even one of X, Y or Z.
        voxel_centre_offsets_mm = (
            self.c1_organ_dose_voxel_centres[candidate_c1_organ_voxel_ids]
            - kernel_centre
        )

        #For each voxel center offset for candidate voxels, check if absolute delta x, delta y, *and* delta z are *all* less than or equal to kernel_radii + self.voxel_half_widths_mm
        #We have essentially made a rectangle that fits perfectly inside our sphere from pass 1, and are now filtering out voxels in the larger sphere that aren't in the rectangle also
        near_enough_on_each_axis = np.all(
            np.abs(voxel_centre_offsets_mm)
            <= kernel_radii + self.voxel_half_widths_mm + 1e-9,
            axis=1,
        )

        # Voxel IDs index the organ-only centre/dose arrays, not XYZ grid coordinates.
        # Keep IDs and offsets in the same order when filtering.
        candidate_c1_organ_voxel_ids = candidate_c1_organ_voxel_ids[
            near_enough_on_each_axis
        ]
        voxel_centre_offsets_mm = voxel_centre_offsets_mm[near_enough_on_each_axis]
        if not len(candidate_c1_organ_voxel_ids):
            return candidate_c1_organ_voxel_ids

        # Third pass (ESSENTIAL): find the closest point of each rectangular
        # voxel box to the ellipsoid centre. On an axis already inside the box,
        # distance is zero; otherwise subtract the box's half-width.

        # We are essentially subtracting the voxel half-width from the absolute
        # distance between each voxel centre and the kernel centre.
        # In essence, this gives us the minimum distance between the kernel centre
        # and the box that defines each voxel, independently along X, Y and Z.
        # EG if you think of a voxel as a rectangular prism, we compute how far
        # the kernel centre is from the nearest part of that prism along each axis.
        # If np.abs(voxel_centre_offsets_mm) - self.voxel_half_widths_mm is negative
        # along an axis, the kernel centre is already within the voxel's extent
        # along that axis, so the distance along that axis is set to 0.
        # NB: distance to voxel is an (N,3) array, not a single distance per voxel
        # Each entry is effectively a abs([dx, dy, dz]) vector 
        distance_to_voxel_box_mm = np.maximum(
            np.abs(voxel_centre_offsets_mm) - self.voxel_half_widths_mm, 0.0
        )

        # Divide each XYZ distance by the corresponding ellipsoid radius.
        # A sum of squared scaled distances <= 1 means the ellipsoid touches
        # that voxel's 3D volume, even if its CENTRE lies outside the kernel.
        # Ellipsoid equation is x^2/rx^2+y^2/ry^2+z^2/rx^2<=1. If all x,y,z of the distance to voxel box are plugged into this equation,
        # they should satisfy it if they are in the ellipsoid
        #in theory we couuld just do the third pass, but having passes one and 2 will make things faster. 
        voxel_intersects_kernel = (
            np.sum((distance_to_voxel_box_mm / kernel_radii) ** 2, axis=1) <= 1.0 + 1e-9
        )

        return candidate_c1_organ_voxel_ids[voxel_intersects_kernel]

    def find_voxel_centres_inside_kernel(
        self,
        kernel_centre_mm: np.ndarray,
        kernel_radii_mm: np.ndarray,
    ) -> np.ndarray:
        """Diagnostic: find dose voxels whose *centres* lie inside a kernel.

        DIAGNOSTICS ONLY: for comparison, ask which C1 voxel *centres* lie
        inside the ellipsoid. This is different from the real ROAD sampling
        method, ``find_voxels_intersecting_kernel()``, which counts any voxel
        whose box touches the ellipsoid. A centre-only test may miss edge voxels.

        Parameters
        ----------
        kernel_centre_mm : array-like, shape (3,)
            Kernel centre in physical X/Y/Z millimetres.
        kernel_radii_mm : array-like, shape (3,)
            Ellipsoid radii in physical X/Y/Z millimetres.

        Returns
        -------
        np.ndarray, dtype int
            IDs (row indices) in ``c1_organ_dose_voxel_centres`` whose
            *centres* are inside or on the ellipsoid.
        """
        kernel_centre = np.asarray(kernel_centre_mm, dtype=float)
        kernel_radii = np.maximum(np.asarray(kernel_radii_mm, dtype=float), 1e-6)

        # The ellipsoid fits inside a sphere of radius at most norm(kernel_radii).
        # Only centres in that larger sphere can possibly pass the next test.
        candidate_c1_organ_voxel_ids = np.asarray(
            self.c1_dose_voxel_kd_tree.query_ball_point(
                kernel_centre, float(np.linalg.norm(kernel_radii)) + 1e-8
            ),
            dtype=int,
        )
        if not len(candidate_c1_organ_voxel_ids):
            return candidate_c1_organ_voxel_ids

        # Divide each XYZ offset by the matching ellipsoid radius, square and
        # add the three components. Values <= 1 are inside the ellipsoid.
        # This deliberately ignores the size of the dose-voxel box.
        ellipsoid_scaled_distance_squared = np.sum(
            (
                (
                    self.c1_organ_dose_voxel_centres[candidate_c1_organ_voxel_ids]
                    - kernel_centre
                ) / kernel_radii
            ) ** 2,
            axis=1,
        )
        return candidate_c1_organ_voxel_ids[
            ellipsoid_scaled_distance_squared <= 1.0 + 1e-9
        ]

def _voxel_positions(image: sitk.Image, indices_zyx: np.ndarray) -> np.ndarray:
    """Convert NumPy voxel indices into physical voxel-centre positions (mm).

    A SimpleITK image contains the information needed to locate any voxel in
    the patient coordinate system:

    * **spacing**: physical distance in mm between neighbouring voxel centres;
    * **direction**: orientation of the image axes in physical space;
    * **image origin**: where this image's voxel index ``(0, 0, 0)`` lies
      in patient coordinates. This is NOT necessarily patient position (0, 0, 0).

    Why do we need this function?
    -----------------------------
    ``np.argwhere(c2_organ_mask)`` gives us voxel *indices*, e.g. ``(z=3,y=2,x=1)``.
    A DIR instead expects a physical XYZ position in millimetres. This
    helper converts a WHOLE array of voxel indices into those positions.
    SimpleITK can convert one index at a time, but NumPy handles all at once.

    NumPy array indices are ``(z, y, x)``, whereas SimpleITK image geometry
    uses ``(x, y, z)``. Mixing up those orders would map the wrong voxels.

    We therefore:

    1. Reverse each index row from ``(z, y, x)`` to ``(x, y, z)``.
    2. Multiply by spacing to convert index steps to millimetres.
    3. Apply the 3 x 3 direction matrix to orient those distances correctly.
    4. Add the image origin to place them in physical space.

    Example: for spacing (2, 2, 3) mm, origin (10, 20, 30) mm and no
    rotation, NumPy index (z=3, y=2, x=1) becomes physical XYZ
    (12, 24, 39) mm: reverse the index, multiply by spacing, add origin.
    Image direction is also applied when its axes are rotated or flipped.

    The mathematical form is origin + direction @ (spacing * index).
    Our indices are *rows*, rather than column vectors, so NumPy writes
    the multiplication as ``xyz @ direction.T``. ``@`` means matrix
    multiplication; ``.T`` transposes the direction matrix.

    Parameters
    ----------
    image : sitk.Image
        The image whose geometry defines the indices.
    indices_zyx : np.ndarray, shape (N, 3)
        Zero-based voxel indices, one row per voxel, in NumPy ``(z,y,x)``
        order. For example, ``np.argwhere(mask_array)``.

    Returns
    -------
    np.ndarray, shape (N, 3)
        Corresponding physical voxel-centre positions in ``(x,y,z)`` order,
        in millimetres (normally DICOM's LPS coordinate system).

    Notes
    -----
    Indices may include fractional values mathematically, although ROAD
    calls this helper using integer voxel indices.
    """
    # Change (z,y,x) array order to (x,y,z), then convert to mm.
    xyz = indices_zyx[:, ::-1] * np.asarray(image.GetSpacing(), dtype=float)

    # SimpleITK provides nine orientation numbers; arrange as a 3x3 matrix.
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)

    # Add the IMAGE origin: the patient-space position of this image's first
    # voxel, not the (0,0,0) origin of the patient coordinate system.
    return xyz @ direction.T + np.asarray(image.GetOrigin(), dtype=float)

def _continuous_indices(image: sitk.Image, positions_mm: np.ndarray) -> np.ndarray:
    """Convert physical positions (mm) into *fractional* image indices.

    Why do we need this function?
    -----------------------------
    KS1 gives us a physical C1 position in millimetres (often between
    voxel centres). To sample the C1 dose array at that position, SciPy
    needs *fractional voxel indices* instead of millimetres.

    This reverses :func:`_voxel_positions` in three steps:

    1. Subtract the IMAGE origin (the physical position of voxel (0,0,0)).
    2. Undo the image's direction/orientation with its inverse matrix.
    3. Divide by voxel spacing to obtain the fractional XYZ indices.

    Example: with origin (10,20,30) mm, spacing (2,2,3) mm and no rotation,
    physical XYZ (12,24,39) mm maps to index (1,2,3). A position halfway
    between the first two X voxel centres gives an X index of 0.5.

    The result stays in SimpleITK XYZ order, NOT NumPy's ZYX order; the
    caller reverses it when indexing a NumPy dose array.

    Parameters
    ----------
    image : sitk.Image
        Image whose coordinate system we are converting into.
    positions_mm : np.ndarray, shape (N, 3)
        Physical points in ``(x,y,z)`` order, measured in mm.

    Returns
    -------
    np.ndarray, shape (N, 3)
        Continuous indices in ``(x,y,z)`` order. For example, an x index of
        10.5 is halfway between voxel centres x=10 and x=11. Points outside
        the image are allowed and yield out-of-range indices.

    See Also
    --------
    _voxel_positions : Convert NumPy voxel indices to physical positions.
    """
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    spacing = np.asarray(image.GetSpacing(), dtype=float)

    # Subtract this image's origin to measure positions relative to its first
    # voxel; then undo its orientation and spacing to recover voxel indices.
    # The transpose is needed because positions are stored as ROW vectors.
    return ((positions_mm - origin) @ np.linalg.inv(direction).T) / spacing

def _kernel_rms_radius(radii_mm: np.ndarray) -> np.ndarray:
    """Summarise each ellipsoid's three radii as one length, in mm.

    KS2–KS4 give three radii (X, Y, Z) for each C2 voxel's ellipsoid.
    To display kernel *size* as one number per voxel, use their
    root-mean-square (RMS):

        magnitude = sqrt((radius_x**2 + radius_y**2 + radius_z**2) / 3)

    Example: radii (3, 4, 0) mm give an RMS radius of sqrt(25/3) = 2.89 mm.
    This does NOT measure dose, displacement, ellipsoid volume or registration
    accuracy: it is just a single display value summarising three radii.

    Parameters
    ----------
    radii_mm : np.ndarray, shape (N, 3)
        One row ``(radius_x, radius_y, radius_z)`` per C2 voxel.

    Returns
    -------
    np.ndarray, shape (N,)
        RMS radius for each C2 voxel, in millimetres.
    """
    return np.sqrt(np.mean(radii_mm ** 2, axis=1))
