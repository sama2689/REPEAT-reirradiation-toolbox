from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping
import logging
import time

import SimpleITK as sitk

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[dict[str, Any]], None]
CancelCheck = Callable[[], None]

INTERPOLATORS: dict[str, int] = {
    "Linear": sitk.sitkLinear,
    "BSpline": sitk.sitkBSpline,
}

_METRICS = {
    "Correlation",
    "MeanSquares",
    "MattesMutualInformation",
}

_OPTIMIZER_DEFAULTS = {
    "gradientConvergenceTolerance": 1e-5,
    "numberOfIterations": 250,
    "maximumNumberOfCorrections": 5,
    "costFunctionConvergenceFactor": 1e7,
}


@dataclass(slots=True)
class BSplineParameters:
    metric: str = "Correlation"
    sampling_strategy: str = "RANDOM"
    sampling_percentage: float = 0.1
    interpolator: str = "Linear"

    use_multiresolution: bool = True
    shrink_factors: list[int] = field(default_factory=lambda: [4, 2, 1])
    smoothing_sigmas: list[float] = field(default_factory=lambda: [2.0, 1.0, 0.0])

    control_point_spacing_mm: float = 25.0
    bspline_order: int = 3
    iterations: int = 250

    window_centre: float | None = None
    window_width: float | None = None


class BSplineRegistration:
    """Configure and run cubic B-Spline registration using SimpleITK's native multi-resolution framework."""

    def __init__(self, parameters: Mapping[str, Any] | BSplineParameters | None = None) -> None:
        self.reset_defaults()
        if parameters:
            self.configure(parameters)

    def reset_defaults(self) -> "BSplineRegistration":
        self.parameters = BSplineParameters()
        return self

    def configure(self, parameters: Mapping[str, Any] | BSplineParameters) -> "BSplineRegistration":
        if isinstance(parameters, BSplineParameters):
            self.parameters = deepcopy(parameters)
        else:
            for key, value in parameters.items():
                if not hasattr(self.parameters, key):
                    logger.warning("Ignoring unknown BSplineRegistration parameter '%s'.", key)
                    continue
                setattr(self.parameters, key, value)
        self._normalize_and_validate()
        return self

    def execute(
        self,
        fixed_image: sitk.Image,
        moving_image: sitk.Image,
        fixed_mask: sitk.Image | None = None,
        moving_mask: sitk.Image | None = None,
        initial_transform: sitk.Transform | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> sitk.Transform:
        cancel_check = cancel_check or (lambda: None)
        p = self.parameters

        fixed_original = sitk.Cast(fixed_image, sitk.sitkFloat32)
        moving_original = sitk.Cast(moving_image, sitk.sitkFloat32)

        fixed_work = fixed_original
        moving_transform = initial_transform if initial_transform is not None else sitk.Transform(
            fixed_work.GetDimension(), sitk.sitkIdentity
        )
        moving_work = sitk.Resample(
            moving_original,
            fixed_work,
            moving_transform,
            sitk.sitkLinear,
            -1000.0,
            moving_original.GetPixelID(),
        )

        if p.window_centre is not None and p.window_width is not None:
            fixed_work = self._apply_window(fixed_work, p.window_centre, p.window_width)
            moving_work = self._apply_window(moving_work, p.window_centre, p.window_width)

        mesh_size = self._mesh_size_from_control_point_spacing(
            fixed_work,
            p.control_point_spacing_mm,
        )
        bspline_init = sitk.BSplineTransformInitializer(
            fixed_work,
            mesh_size,
            order=p.bspline_order,
        )

        reg = sitk.ImageRegistrationMethod()
        self._configure_metric(reg, p.metric)
        self._configure_sampling(reg, p.sampling_strategy, p.sampling_percentage)
        reg.SetInterpolator(INTERPOLATORS[p.interpolator])

        reg.SetOptimizerAsLBFGSB(
            gradientConvergenceTolerance=_OPTIMIZER_DEFAULTS["gradientConvergenceTolerance"],
            numberOfIterations=p.iterations,
            maximumNumberOfCorrections=_OPTIMIZER_DEFAULTS["maximumNumberOfCorrections"],
            costFunctionConvergenceFactor=_OPTIMIZER_DEFAULTS["costFunctionConvergenceFactor"],
        )

        if p.use_multiresolution:
            reg.SetShrinkFactorsPerLevel(p.shrink_factors)
            reg.SetSmoothingSigmasPerLevel(p.smoothing_sigmas)

        reg.SetInitialTransform(bspline_init, inPlace=False)

        def _iteration_event() -> None:
            cancel_check()
            self._emit_progress(
                progress_callback,
                stage="iteration",
                level=reg.GetCurrentLevel() + 1,
                total_levels=len(p.shrink_factors) if p.use_multiresolution else 1,
                iteration=reg.GetOptimizerIteration() + 1,
                metric=self._safe_metric(reg),
            )

        def _multiresolution_event() -> None:
            cancel_check()
            level = reg.GetCurrentLevel() + 1
            self._emit_progress(
                progress_callback,
                stage="level_start",
                level=level,
                total_levels=len(p.shrink_factors) if p.use_multiresolution else 1,
                iteration=0,
                metric=self._safe_metric(reg),
            )

        reg.AddCommand(sitk.sitkIterationEvent, _iteration_event)
        reg.AddCommand(sitk.sitkMultiResolutionIterationEvent, _multiresolution_event)

        cancel_check()
        self._emit_progress(
            progress_callback,
            stage="start",
            level=0,
            total_levels=len(p.shrink_factors) if p.use_multiresolution else 1,
            iteration=0,
            metric=None,
        )

        start = time.perf_counter()
        transform = reg.Execute(fixed_work, moving_work)
        duration = time.perf_counter() - start
        cancel_check()

        final_transform = self._compose_total_transform(
            initial_transform,
            transform,
        )

        self._emit_progress(
            progress_callback,
            stage="level_complete",
            level=len(p.shrink_factors) if p.use_multiresolution else 1,
            total_levels=len(p.shrink_factors) if p.use_multiresolution else 1,
            iteration=reg.GetOptimizerIteration() + 1,
            metric=self._safe_metric(reg),
            registration_time=duration,
            stop_condition=reg.GetOptimizerStopConditionDescription(),
        )

        return final_transform

    def _normalize_and_validate(self) -> None:
        p = self.parameters
        p.metric = str(p.metric).strip().replace(" ", "")
        if p.metric == "ANTSNeighborhoodCorrelation":
            pass
        if p.metric not in _METRICS:
            raise ValueError(f"Unknown B-Spline metric: {p.metric}")

        p.sampling_strategy = str(p.sampling_strategy).strip().upper()
        if p.sampling_strategy not in {"NONE", "RANDOM", "REGULAR"}:
            raise ValueError(f"Unknown sampling strategy: {p.sampling_strategy}")

        p.sampling_percentage = float(p.sampling_percentage)
        if not 0.0 < p.sampling_percentage <= 1.0:
            raise ValueError("sampling_percentage must be greater than 0 and at most 1.")

        p.interpolator = self._normalize_interpolator(p.interpolator)
        p.use_multiresolution = bool(p.use_multiresolution)
        p.shrink_factors = self._coerce_int_list(p.shrink_factors, "shrink_factors")
        p.smoothing_sigmas = self._coerce_float_list(p.smoothing_sigmas, "smoothing_sigmas")
        p.control_point_spacing_mm = float(p.control_point_spacing_mm)
        p.bspline_order = int(p.bspline_order)
        p.iterations = int(p.iterations)

        if p.control_point_spacing_mm <= 0.0:
            raise ValueError("control_point_spacing_mm must be greater than 0.")
        if p.bspline_order < 1 or p.bspline_order > 5:
            raise ValueError("bspline_order must be between 1 and 5.")
        if p.iterations < 1:
            raise ValueError("iterations must be at least 1.")
        if p.use_multiresolution and len(p.shrink_factors) != len(p.smoothing_sigmas):
            raise ValueError("shrink_factors and smoothing_sigmas must have the same length.")
        if not p.shrink_factors:
            raise ValueError("shrink_factors must not be empty.")
        if p.window_centre is not None:
            p.window_centre = float(p.window_centre)
        if p.window_width is not None:
            p.window_width = float(p.window_width)
            if p.window_width <= 0.0:
                raise ValueError("window_width must be greater than 0.")

    @staticmethod
    def _normalize_interpolator(interpolator: Any) -> str:
        if isinstance(interpolator, int):
            for name, value in INTERPOLATORS.items():
                if value == interpolator:
                    return name
        value = str(interpolator).strip()
        aliases = {
            "sitkLinear": "Linear",
            "sitkBSpline": "BSpline",
            "sitkCosineWindowedSinc": "CosineWindowedSinc",
            "sitkWelchWindowedSinc": "WelchWindowedSinc",
            "sitkHammingWindowedSinc": "HammingWindowedSinc",
        }
        value = aliases.get(value, value)
        if value not in INTERPOLATORS:
            raise ValueError(f"Unknown interpolator: {interpolator}")
        return value

    @staticmethod
    def _configure_metric(reg: sitk.ImageRegistrationMethod, metric: str) -> None:
        if metric == "Correlation":
            reg.SetMetricAsCorrelation()
        elif metric == "MeanSquares":
            reg.SetMetricAsMeanSquares()
        elif metric == "MattesMutualInformation":
            reg.SetMetricAsMattesMutualInformation()
        elif metric == "JointHistogramMutualInformation":
            reg.SetMetricAsJointHistogramMutualInformation()
        elif metric == "ANTSNeighborhoodCorrelation":
            reg.SetMetricAsANTSNeighborhoodCorrelation(radius=4)
        else:
            raise ValueError(f"Unknown metric: {metric}")

    @staticmethod
    def _configure_sampling(reg: sitk.ImageRegistrationMethod, strategy: str, percentage: float) -> None:
        if strategy == "NONE":
            reg.SetMetricSamplingStrategy(reg.NONE)
        elif strategy == "RANDOM":
            reg.SetMetricSamplingStrategy(reg.RANDOM)
            reg.SetMetricSamplingPercentage(percentage)
        elif strategy == "REGULAR":
            reg.SetMetricSamplingStrategy(reg.REGULAR)
            reg.SetMetricSamplingPercentage(percentage)
        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")

    @staticmethod
    def _apply_window(image: sitk.Image, centre: float, width: float) -> sitk.Image:
        return sitk.IntensityWindowing(
            image,
            windowMinimum=centre - width / 2.0,
            windowMaximum=centre + width / 2.0,
            outputMinimum=0.0,
            outputMaximum=1.0,
        )

    @staticmethod
    def _mesh_size_from_control_point_spacing(image: sitk.Image, spacing_mm: float) -> list[int]:
        extents = [(size - 1) * spacing for size, spacing in zip(image.GetSize(), image.GetSpacing())]
        return [max(1, int(round(extent / spacing_mm))) for extent in extents]

    @staticmethod
    def _compose_total_transform(
        initial_transform: sitk.Transform | None,
        deformable_transform: sitk.Transform,
    ) -> sitk.Transform:
        if initial_transform is None:
            return deformable_transform
        composite = sitk.CompositeTransform(initial_transform.GetDimension())
        composite.AddTransform(initial_transform)
        composite.AddTransform(deformable_transform)
        return composite

    @staticmethod
    def _coerce_int_list(value: Any, name: str) -> list[int]:
        if isinstance(value, int):
            return [int(value)]
        if isinstance(value, (list, tuple)):
            return [int(v) for v in value]
        raise TypeError(f"{name} must be an int or a list of ints.")

    @staticmethod
    def _coerce_float_list(value: Any, name: str) -> list[float]:
        if isinstance(value, (int, float)):
            return [float(value)]
        if isinstance(value, (list, tuple)):
            return [float(v) for v in value]
        raise TypeError(f"{name} must be a float or a list of floats.")

    @staticmethod
    def _safe_metric(reg: sitk.ImageRegistrationMethod) -> float | None:
        try:
            return float(reg.GetMetricValue())
        except Exception:
            return None

    @staticmethod
    def _emit_progress(callback: ProgressCallback | None, **payload: Any) -> None:
        if callback is not None:
            callback(dict(payload))
