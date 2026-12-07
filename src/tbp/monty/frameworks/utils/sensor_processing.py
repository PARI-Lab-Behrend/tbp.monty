# Copyright 2025-2026 Thousand Brains Project
# Copyright 2023-2024 Numenta Inc.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.ndimage import map_coordinates
from skimage.color import rgb2hsv

from tbp.monty.frameworks.utils.spatial_arithmetics import (
    get_angle_torch,
    get_right_hand_angle,
    non_singular_mat,
    normalize,
)

logger = logging.getLogger(__name__)

FLAT_THRESHOLD = 0.001

# Supported encoding schemes that map raw LTP codes onto histogram bins.
#   "ror": rotation-invariant (rotate-to-minimum); orientation is discarded.
#   "uniform": rotation-invariant uniform patterns (ROR applied); each uniform
#              pattern collapses onto its number of ones.
LTPEncoding = Literal["ror", "uniform"]

# Key under which the sensor module reports the grayscale intensity statistics
# ([mean, variance]) of the patch used to compute the LTP histogram. This is
# metadata about the observation (not a feature to be matched): the matching step
# uses it to decide whether the LTP texture signal is reliable enough to trust.
LTP_PIXEL_STATS_KEY = "ltp_pixel_stats"

#: Texture feature keys. None of them decides whether a graph node is new or
#: redundant, so adding or removing one leaves the stored nodes unchanged.
TEXTURE_FEATURES = frozenset(
    {
        "ltp",
        "ltp_rgb",
        "ltp_hsv",
        "ltp_rgb_rel",
        "gabor",
        "gabor_rgb",
        "gabor_hsv",
        "gabor_contrast",
        "gabor_rgb_contrast",
    }
)

# Number of color channels whose histograms are concatenated to form the `ltp_rgb`
# feature.
LTP_RGB_N_CHANNELS = 3

# Number of channels (hue, saturation, value) whose histograms are concatenated to
# form the `ltp_hsv` feature.
LTP_HSV_N_CHANNELS = 3

# Period of the hue channel once `get_ltp_hsv_texture_feature_vector` has rescaled
# it to the 0-255 range the LTP threshold is calibrated for. `rgb2hsv` returns hue
# in [0, 1) with 1.0 identified with 0.0, so the rescaled channel wraps at 255.
HUE_PERIOD = 255.0

def wrap_to_period(values: np.ndarray, period: float) -> np.ndarray:
    """Wrap signed differences of a circular quantity into a symmetric interval.

    Args:
        values: Signed differences to wrap.
        period: Period of the circular quantity.

    Returns:
        The differences wrapped into ``[-period / 2, period / 2)``, so that the
        shortest way round the circle is always the one reported: on a 0-255 hue
        channel a step from 250 to 5 is ``+10``, not ``-245``.
    """
    half_period = period / 2.0
    return np.mod(values + half_period, period) - half_period


def _normalize_histogram(histogram: np.ndarray) -> np.ndarray:
    """L1-normalize a histogram in place.

    The epsilon in the denominator makes a histogram that collected no mass at all
    normalize to zeros rather than NaN. That is the correct neutral outcome and not
    merely a guard: a zero histogram scores the maximum Hellinger distance of 1.0
    against every stored node, so the feature contributes zero evidence everywhere
    and the observation neither helps nor penalizes any hypothesis. Emitting a
    uniform histogram instead would be worse, since a uniform histogram is *not*
    equidistant from the stored nodes and would fabricate differential evidence
    from an observation that carried none.

    Args:
        histogram: Raw (unnormalized) histogram counts or weights.

    Returns:
        The L1-normalized histogram.
    """
    histogram /= histogram.sum() + 1e-6
    return histogram


def _masked_values_and_weights(
    codes: np.ndarray,
    mask: np.ndarray | None,
    weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Select the code values and per-pixel weights that feed a histogram.

    Args:
        codes: Encoded pattern codes, one per pixel.
        mask: Optional boolean array selecting contributing pixels.
        weights: Optional per-pixel weights, same shape as ``codes``.

    Returns:
        The selected codes and the matching weights (or ``None`` when unweighted).

    Raises:
        ValueError: If ``weights`` is provided but its shape does not match
            ``codes``.
    """
    if weights is None:
        selected_weights = None
    else:
        selected_weights = np.asarray(weights, dtype=np.float64)
        if selected_weights.shape != codes.shape:
            raise ValueError(
                "`weights` shape must match the patch shape, got "
                f"{selected_weights.shape} vs {codes.shape}."
            )

    if mask is None:
        return codes.ravel(), (
            None if selected_weights is None else selected_weights.ravel()
        )
    return codes[mask], (None if selected_weights is None else selected_weights[mask])

def get_ltp_texture_feature_vector(
    image_array: np.ndarray,
    config,
    mask: np.ndarray | None = None,
    circular_period: float | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Build an LTP texture feature vector for an image patch.

    Args:
        image_array: 2D grayscale image patch.
        config: Texture-extraction config. Must contain a ``texture_extraction``
            entry keyed by either ``local_ternary_pattern`` (with
            ``n_neighbors``, ``radius``, ``threshold``, and an optional
            ``method`` of ``"ror"`` or ``"uniform"``), ``local_binary_pattern``
            (the same minus ``threshold``; the LBP control condition), or
            ``multi_scale`` (a list of such configs whose histograms are
            concatenated and renormalized).
        mask: Optional boolean array, same shape as ``image_array``, selecting
            which pixels contribute to the histogram. Pixels where the mask is
            ``False`` (e.g. off-object background) are excluded.
        circular_period: Optional period of a circular channel (e.g. `HUE_PERIOD`
            for the rescaled hue channel). When set, neighbors are interpolated and
            compared around the circle instead of on a line. ``None`` (the default)
            leaves the linear behavior used by every non-angular channel untouched.
        weights: Optional per-pixel weights, same shape as ``image_array``, applied
            when accumulating the histogram. Used to down-weight pixels whose value
            is unreliable (e.g. hue at low saturation) without dropping them.

    Returns:
        The normalized texture histogram.

    Raises:
        ValueError: If the texture extraction method is unknown, or if
            ``circular_period`` is combined with the ``local_binary_pattern``
            control condition, whose plain ``neighbor >= center`` comparison has no
            well-defined circular analogue.
    """
    texture_extraction_config = config["texture_extraction"]

    method_name, method_config = next(iter(texture_extraction_config.items()))

    if method_name == "local_ternary_pattern":
        result = local_ternary_pattern_and_hist(
            image_array,
            n_neighbors=method_config["n_neighbors"],
            radius=method_config["radius"],
            threshold=method_config["threshold"],
            method=method_config.get("method", "ror"),
            mask=mask,
            circular_period=circular_period,
            weights=weights,
        )

    elif method_name == "local_binary_pattern":
        if circular_period is not None:
            raise ValueError(
                "`circular_period` is not supported by `local_binary_pattern`: its "
                "`neighbor >= center` comparison has no well-defined analogue on a "
                "circle. Use `local_ternary_pattern` for angular channels."
            )
        result = local_binary_pattern_and_hist(
            image_array,
            n_neighbors=method_config["n_neighbors"],
            radius=method_config["radius"],
            method=method_config.get("method", "ror"),
            mask=mask,
            weights=weights,
        )

    elif method_name == "multi_scale":
        all_hists = []
        for nested_cfg in method_config:
            nested_texture_config = {"texture_extraction": nested_cfg}
            result = get_ltp_texture_feature_vector(
                image_array,
                nested_texture_config,
                mask=mask,
                circular_period=circular_period,
                weights=weights,
            )
            hist = np.asarray(result, dtype=np.float32)
            all_hists.append(hist)

        multi_hist = np.concatenate(all_hists)
        multi_hist /= multi_hist.sum() + 1e-6
        return multi_hist

    else:
        raise ValueError(f"Unknown texture extraction method: {method_name}")

    return result

def get_ltp_rgb_texture_feature_vector(
    rgb_patch: np.ndarray,
    config,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build a per-color-channel LTP texture feature vector for an image patch.

    The R, G and B channels are each histogrammed independently with the same
    ``config``, and their histograms are concatenated. Unlike the multi-scale case,
    the concatenation is *not* renormalized: every channel keeps its own L1
    normalization, so the channels contribute equally to the Hellinger distance
    computed over the concatenation during matching. That distance works out to the
    root-mean-square of the per-channel distances, so the channels are effectively
    compared independently and then pooled.

    Args:
        rgb_patch: Image patch of shape ``(H, W, C)`` with ``C >= 3``. Only the
            first three channels are used, so an RGBA patch may be passed directly.
        config: Texture-extraction config, as accepted by
            :func:`get_ltp_texture_feature_vector`.
        mask: Optional boolean array of shape ``(H, W)`` selecting which pixels
            contribute to the histograms. The same mask is applied to every channel.

    Returns:
        The concatenated per-channel texture histograms, ordered R, G, B.

    Raises:
        ValueError: If ``rgb_patch`` does not have at least three color channels.
    """
    if rgb_patch.ndim != 3 or rgb_patch.shape[-1] < LTP_RGB_N_CHANNELS:
        raise ValueError(
            "`rgb_patch` must have shape (H, W, C) with at least "
            f"{LTP_RGB_N_CHANNELS} color channels, got {rgb_patch.shape}."
        )

    channel_hists = [
        get_ltp_texture_feature_vector(rgb_patch[:, :, channel], config, mask=mask)
        for channel in range(LTP_RGB_N_CHANNELS)
    ]

    return np.concatenate(channel_hists).astype(np.float32, copy=False)

def get_ltp_hsv_texture_feature_vector(
    rgb_patch: np.ndarray,
    config,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build a per-HSV-channel LTP texture feature vector for an image patch.

    The RGB patch is converted to HSV and the hue, saturation and value channels
    are each histogrammed independently with the same ``config``, exactly as
    :func:`get_ltp_rgb_texture_feature_vector` does for R, G and B; the three
    histograms are concatenated without renormalization, so each keeps its own L1
    normalization and the Hellinger distance over the concatenation is the
    root-mean-square of the per-channel distances.

    Where ``ltp_rgb`` sees texture in three correlated additive primaries, this
    feature separates the texture of brightness (V, close to the grayscale ``ltp``),
    vividness (S) and hue (H). The H and S channels are less sensitive to overall
    illumination level than R/G/B, which can help under dim or uneven lighting.

    Hue is a circular quantity and is treated as one by default. Two corrections
    are applied to the H channel only, and neither touches S or V:

    - **Circular codes.** Neighbors are interpolated around the hue circle and the
      neighbor-minus-center difference is wrapped into a half-period interval, so a
      step from hue 250 to hue 5 reads as +10 rather than -245. Under the linear
      treatment, smooth hue variation across the 0/255 wrap saturated both the
      positive and the negative code, so reds emitted a near-noise histogram.
    - **Saturation weighting.** Hue is numerically meaningless as saturation
      approaches zero (`rgb2hsv` reports an arbitrary hue for a gray pixel), so each
      pixel's contribution to the H histogram is weighted by its own saturation.
      Desaturated pixels fade out of the histogram instead of injecting noise into
      it, and no hard threshold has to be chosen. Weighting changes the shape of the
      H histogram but not its mass, so the three channels stay equally weighted in
      the concatenation. The one exception is a patch with no saturated pixels at
      all: its H histogram collects no mass, normalizes to zeros, and therefore
      contributes no evidence for that observation -- which is the right answer for
      a gray patch, whose hue is undefined.

    Both corrections can be switched off through ``config`` to reproduce the
    original linear-hue feature for comparison -- set ``hue_handling`` to
    ``"linear"`` and/or ``hue_saturation_weighting`` to ``False``.

    Args:
        rgb_patch: Image patch of shape ``(H, W, C)`` with ``C >= 3``. Only the
            first three channels are used, so an RGBA patch may be passed
            directly. Values may be uint8 ``[0, 255]`` or float ``[0, 1]``.
        config: Texture-extraction config, as accepted by
            :func:`get_ltp_texture_feature_vector`.
        mask: Optional boolean array of shape ``(H, W)`` selecting which pixels
            contribute to the histograms. The same mask is applied to every
            channel.

    Returns:
        The concatenated per-channel texture histograms, ordered H, S, V.

    Raises:
        ValueError: If ``rgb_patch`` does not have at least three color channels.
    """
    if rgb_patch.ndim != 3 or rgb_patch.shape[-1] < LTP_HSV_N_CHANNELS:
        raise ValueError(
            "`rgb_patch` must have shape (H, W, C) with at least "
            f"{LTP_HSV_N_CHANNELS} color channels, got {rgb_patch.shape}."
        )

    rgb = rgb_patch[:, :, :LTP_HSV_N_CHANNELS].astype(np.float32)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    # rgb2hsv returns H, S, V each in [0, 1]; rescale to the 0-255 range the LTP
    # threshold (default 5.0) is calibrated for, matching the grayscale path.
    hsv_patch = rgb2hsv(rgb) * 255.0

    hue_is_circular = config.get("hue_handling", "circular") == "circular"
    weight_hue_by_saturation = config.get("hue_saturation_weighting", True)

    # Saturation back in [0, 1], used as the per-pixel confidence in that pixel's hue.
    saturation_weights = hsv_patch[:, :, 1] / 255.0

    channel_hists = []
    for channel in range(LTP_HSV_N_CHANNELS):
        is_hue_channel = channel == 0
        channel_hists.append(
            get_ltp_texture_feature_vector(
                hsv_patch[:, :, channel],
                config,
                mask=mask,
                circular_period=(
                    HUE_PERIOD if is_hue_channel and hue_is_circular else None
                ),
                weights=(
                    saturation_weights
                    if is_hue_channel and weight_hue_by_saturation
                    else None
                ),
            )
        )

    return np.concatenate(channel_hists).astype(np.float32, copy=False)

#: Default Gabor bank: 4 orientations x 3 wavelengths (pixels) -> 12 filters, and
#: per filter the mean and std of the response magnitude -> 24 values per channel.
GABOR_DEFAULT_WAVELENGTHS = (4.0, 8.0, 16.0)
GABOR_DEFAULT_N_ORIENTATIONS = 4

GaborMethod = Literal["fft", "spatial"]


@lru_cache(maxsize=None)
def _gabor_kernels(
    wavelengths: tuple[float, ...], n_orientations: int
) -> tuple[np.ndarray, ...]:
    """Complex Gabor kernels, wavelength-major then orientation (cached)."""
    from skimage.filters import gabor_kernel

    return tuple(
        np.asarray(gabor_kernel(1.0 / wavelength, theta=np.pi * k / n_orientations))
        for wavelength in wavelengths
        for k in range(n_orientations)
    )


def _gabor_magnitudes(
    channel: np.ndarray, kernels: tuple[np.ndarray, ...], method: GaborMethod
) -> list[np.ndarray]:
    """Response magnitude of each kernel over ``channel``, same shape as ``channel``.

    The channel is reflect-padded by the largest kernel half-width and the result
    cropped back, so the ``fft`` and ``spatial`` paths compute the same values (to
    floating-point precision) and neither treats the patch border as black.
    """
    from scipy.ndimage import convolve
    from scipy.signal import fftconvolve

    pad = max(k.shape[0] for k in kernels) // 2
    pad = min(pad, min(channel.shape) - 1)  # numpy reflect padding limit
    padded = np.pad(channel, pad, mode="reflect")
    crop = (slice(pad, pad + channel.shape[0]), slice(pad, pad + channel.shape[1]))

    magnitudes = []
    for kernel in kernels:
        if method == "fft":
            response = fftconvolve(padded, kernel, mode="same")
        elif method == "spatial":
            response = convolve(padded, kernel.real, mode="reflect") + 1j * convolve(
                padded, kernel.imag, mode="reflect"
            )
        else:
            raise ValueError(f"Unknown Gabor method {method!r}; use 'fft' or 'spatial'.")
        magnitudes.append(np.abs(response[crop]))
    return magnitudes


def get_gabor_texture_feature_vector(
    channel: np.ndarray,
    config: dict | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Gabor texture descriptor of one image channel.

    A bank of ``n_orientations`` x ``len(wavelengths)`` complex Gabor filters
    (``skimage.filters.gabor_kernel``) is applied to the channel; for each filter
    the mean and standard deviation of the response magnitude over the selected
    pixels form two values. The vector is L2-normalized, so it describes the
    *shape* of the texture's frequency/orientation energy rather than its overall
    contrast, and two descriptors are compared by Euclidean distance (in [0, 2]).

    Args:
        channel: 2-D image channel; integer images are scaled from 0-255 to 0-1.
        config: Optional ``{"wavelengths": [...], "n_orientations": int,
            "method": "fft" | "spatial", "normalize": bool}``. Defaults:
            wavelengths 4, 8, 16 px, 4 orientations, ``fft``, ``normalize``
            True. With ``normalize`` False the raw statistics are returned (on the
            0-1 pixel scale), keeping the patch's contrast and, across color
            channels, its per-channel energy; see
            :func:`get_gabor_contrast_texture_feature_vector`.
        mask: Optional boolean array, same shape as ``channel``, selecting the
            pixels the statistics are taken over. Filtering always runs over the
            full channel.

    Returns:
        ``2 * n_filters`` float32 values (mean, std per filter, wavelength-major).
        All zeros if the mask selects no pixel or every response is zero; a zero
        vector is equidistant (distance 1) from every unit-norm stored descriptor,
        so it contributes no differential evidence.
    """
    config = config or {}
    wavelengths = tuple(float(w) for w in config.get("wavelengths", GABOR_DEFAULT_WAVELENGTHS))
    n_orientations = int(config.get("n_orientations", GABOR_DEFAULT_N_ORIENTATIONS))
    method = config.get("method", "fft")

    image = np.asarray(channel, dtype=np.float64)
    if np.issubdtype(np.asarray(channel).dtype, np.integer):
        image = image / 255.0
    kernels = _gabor_kernels(wavelengths, n_orientations)
    n_values = 2 * len(kernels)

    if mask is not None and not np.any(mask):
        return np.zeros(n_values, dtype=np.float32)
    values = []
    for magnitude in _gabor_magnitudes(image, kernels, method):
        selected = magnitude if mask is None else magnitude[mask]
        values.extend((selected.mean(), selected.std()))
    vector = np.asarray(values)
    if not config.get("normalize", True):
        return vector.astype(np.float32)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return np.zeros(n_values, dtype=np.float32)
    return (vector / norm).astype(np.float32)


def get_gabor_rgb_texture_feature_vector(
    rgb_patch: np.ndarray,
    config: dict | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-channel Gabor descriptors of the R, G and B channels, concatenated.

    Each channel keeps its own L2 normalization, so the channels contribute
    equally to the Euclidean distance over the concatenation (the color analogue
    of :func:`get_ltp_rgb_texture_feature_vector`).

    Args:
        rgb_patch: ``(H, W, C)`` patch with ``C >= 3``; only R, G, B are used.
        config: As for :func:`get_gabor_texture_feature_vector`.
        mask: Optional ``(H, W)`` boolean pixel selection, shared by all channels.

    Returns:
        ``3 * 2 * n_filters`` float32 values, ordered R, G, B.

    Raises:
        ValueError: If ``rgb_patch`` has fewer than three channels.
    """
    if rgb_patch.ndim != 3 or rgb_patch.shape[-1] < LTP_RGB_N_CHANNELS:
        raise ValueError(
            "`rgb_patch` must have shape (H, W, C) with at least "
            f"{LTP_RGB_N_CHANNELS} color channels, got {rgb_patch.shape}."
        )
    return np.concatenate(
        [
            get_gabor_texture_feature_vector(rgb_patch[:, :, c], config, mask=mask)
            for c in range(LTP_RGB_N_CHANNELS)
        ]
    ).astype(np.float32, copy=False)


def get_gabor_hsv_texture_feature_vector(
    rgb_patch: np.ndarray,
    config: dict | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-channel Gabor descriptors of hue, saturation and value, concatenated.

    Hue is circular, and filtering it directly would turn the 0/360 wrap into a
    false edge. It is therefore represented by the two smooth channels
    ``S * cos(H)`` and ``S * sin(H)`` (saturation-weighted, so the hue of
    near-gray pixels, which is noise, carries little energy), followed by S and V.

    Args:
        rgb_patch: ``(H, W, C)`` patch with ``C >= 3``; only R, G, B are used.
        config: As for :func:`get_gabor_texture_feature_vector`.
        mask: Optional ``(H, W)`` boolean pixel selection, shared by all channels.

    Returns:
        ``4 * 2 * n_filters`` float32 values, ordered S*cos(H), S*sin(H), S, V.

    Raises:
        ValueError: If ``rgb_patch`` has fewer than three channels.
    """
    if rgb_patch.ndim != 3 or rgb_patch.shape[-1] < LTP_HSV_N_CHANNELS:
        raise ValueError(
            "`rgb_patch` must have shape (H, W, C) with at least "
            f"{LTP_HSV_N_CHANNELS} color channels, got {rgb_patch.shape}."
        )
    rgb = rgb_patch[:, :, :LTP_HSV_N_CHANNELS].astype(np.float64)
    if np.issubdtype(rgb_patch.dtype, np.integer):
        rgb = rgb / 255.0
    hsv = rgb2hsv(rgb)
    hue, sat, val = 2 * np.pi * hsv[..., 0], hsv[..., 1], hsv[..., 2]
    channels = (sat * np.cos(hue), sat * np.sin(hue), sat, val)
    return np.concatenate(
        [get_gabor_texture_feature_vector(ch, config, mask=mask) for ch in channels]
    ).astype(np.float32, copy=False)


#: Contrast-preserving Gabor bank (decided 2026-10-08, before any result): no
#: per-channel normalization, so brightness contrast and per-channel color energy
#: are kept (the normalized bank is blind to both); wavelengths 3, 6, 12 px reach
#: the fine grain LTP's 1-px neighbors see and drop the 16-px filter, whose 55x55
#: kernel mostly measured shading across a 64-px patch.
GABOR_CONTRAST_CONFIG = {
    "wavelengths": (3.0, 6.0, 12.0),
    "n_orientations": GABOR_DEFAULT_N_ORIENTATIONS,
    "normalize": False,
}


def get_gabor_contrast_texture_feature_vector(
    channel: np.ndarray,
    config: dict | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Contrast-preserving Gabor descriptor of one channel (feature ``gabor_contrast``).

    :func:`get_gabor_texture_feature_vector` with :data:`GABOR_CONTRAST_CONFIG`
    (entries of ``config`` override it): mean and std of each filter's response
    magnitude, not normalized, so doubling the patch contrast doubles the vector.

    Args:
        channel: 2-D image channel; integer images are scaled from 0-255 to 0-1.
        config: Optional overrides of :data:`GABOR_CONTRAST_CONFIG`.
        mask: Optional boolean pixel selection, as for the normalized descriptor.

    Returns:
        ``2 * n_filters`` float32 values (24 with the default bank).
    """
    return get_gabor_texture_feature_vector(
        channel, {**GABOR_CONTRAST_CONFIG, **(config or {})}, mask=mask
    )


def get_gabor_rgb_contrast_texture_feature_vector(
    rgb_patch: np.ndarray,
    config: dict | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Contrast-preserving Gabor descriptors of R, G, B (feature ``gabor_rgb_contrast``).

    Args:
        rgb_patch: ``(H, W, C)`` patch with ``C >= 3``; only R, G, B are used.
        config: Optional overrides of :data:`GABOR_CONTRAST_CONFIG`.
        mask: Optional ``(H, W)`` boolean pixel selection, shared by all channels.

    Returns:
        ``3 * 2 * n_filters`` float32 values, ordered R, G, B.
    """
    return get_gabor_rgb_texture_feature_vector(
        rgb_patch, {**GABOR_CONTRAST_CONFIG, **(config or {})}, mask=mask
    )


#: Relative LTP threshold (feature ``ltp_rgb_rel``, decided 2026-10-08): each
#: channel's threshold is this multiple of the channel's std over the patch's
#: on-object pixels. 0.58 = 5 / 8.62, the median on-object grayscale std of the
#: ambient Prelim A walks over both datasets, so a median-contrast patch keeps the
#: absolute threshold 5 the other LTP features use.
LTP_RELATIVE_THRESHOLD_SCALE = 0.58
#: Floor on the relative threshold (gray levels), so a nearly flat patch does not
#: turn 1-level quantization steps into codes (a neighbor counts as brighter when
#: the difference is >= the threshold, hence 1.5 rather than 1).
LTP_RELATIVE_THRESHOLD_FLOOR = 1.5


def get_ltp_rgb_relative_texture_feature_vector(
    rgb_patch: np.ndarray,
    config,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-channel LTP with a contrast-relative threshold (feature ``ltp_rgb_rel``).

    As :func:`get_ltp_rgb_texture_feature_vector`, except that each channel's
    ternary threshold is ``scale * std`` of that channel over the selected pixels
    (at least ``floor``) instead of a fixed number of gray levels. Scaling a
    channel's contrast or brightness by a common factor then leaves its codes,
    and hence the histogram, unchanged (above the floor): the feature describes
    the *pattern* of brighter/darker neighbors, not the strength of the contrast.
    It is the ablation separating LTP's pattern from its contrast information.

    Args:
        rgb_patch: Image patch of shape ``(H, W, C)`` with ``C >= 3``.
        config: Texture-extraction config with a ``local_ternary_pattern`` entry
            (its ``threshold`` is replaced per channel). Optional top-level keys
            ``relative_threshold_scale`` and ``relative_threshold_floor`` override
            :data:`LTP_RELATIVE_THRESHOLD_SCALE` and
            :data:`LTP_RELATIVE_THRESHOLD_FLOOR`.
        mask: Optional boolean ``(H, W)`` pixel selection for both the histogram
            and the channel std; if it selects no pixel, the std is taken over the
            whole patch.

    Returns:
        The concatenated per-channel texture histograms, ordered R, G, B.

    Raises:
        ValueError: If ``rgb_patch`` has fewer than three channels, or ``config``
            is not a ``local_ternary_pattern`` config.
    """
    if rgb_patch.ndim != 3 or rgb_patch.shape[-1] < LTP_RGB_N_CHANNELS:
        raise ValueError(
            "`rgb_patch` must have shape (H, W, C) with at least "
            f"{LTP_RGB_N_CHANNELS} color channels, got {rgb_patch.shape}."
        )
    ltp_config = config["texture_extraction"].get("local_ternary_pattern")
    if ltp_config is None:
        raise ValueError("`ltp_rgb_rel` needs a `local_ternary_pattern` config.")
    scale = config.get("relative_threshold_scale", LTP_RELATIVE_THRESHOLD_SCALE)
    floor = config.get("relative_threshold_floor", LTP_RELATIVE_THRESHOLD_FLOOR)

    use_mask = mask is not None and np.any(mask)
    channel_hists = []
    for channel in range(LTP_RGB_N_CHANNELS):
        values = rgb_patch[:, :, channel].astype(np.float64)
        spread = float(values[mask].std() if use_mask else values.std())
        channel_config = {
            "texture_extraction": {
                "local_ternary_pattern": {
                    **ltp_config,
                    "threshold": max(scale * spread, floor),
                }
            }
        }
        channel_hists.append(
            get_ltp_texture_feature_vector(
                rgb_patch[:, :, channel], channel_config, mask=mask
            )
        )
    return np.concatenate(channel_hists).astype(np.float32, copy=False)

def local_ternary_pattern_and_hist(
    gray_patch: np.ndarray,
    n_neighbors: int = 8,
    radius: float = 1.0,
    threshold: float = 5.0,
    method: LTPEncoding = "ror",
    mask: np.ndarray | None = None,
    circular_period: float | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Local Ternary Pattern features and histogram for a grayscale image patch.

    This implementation leverages the standard split-LTP formulation from Tan and
    Triggs (2010):
    - Positive pattern: neighbor >= center + threshold
    - Negative pattern: neighbor <= center - threshold

    The positive and negative codes are encoded with the requested ``method`` and
    histogrammed separately, then concatenated and L1-normalized.

    Args:
        gray_patch: grayscale image patch.
        n_neighbors: Number of neighbors to consider in the circular neighborhood.
        radius: Radius of the neighborhood in pixels.
        threshold: Threshold for the local ternary pattern.
        method: Encoding scheme mapping raw codes to histogram bins, either
            ``"ror"`` (rotation invariant) or ``"uniform"`` (rotation-invariant
            uniform patterns).
        mask: Optional boolean array, same shape as ``gray_patch``, selecting
            which pixels contribute to the histogram. Pixels where the mask is
            ``False`` (e.g. off-object background) are excluded. The LTP codes
            are still computed over the full patch, so masked-in pixels near the
            mask boundary continue to sample their (possibly masked-out)
            neighbors.
        circular_period: Optional period of a circular channel, forwarded to
            :func:`ltp_codes`. ``None`` keeps the linear comparison.
        weights: Optional per-pixel weights, same shape as ``gray_patch``, applied
            when accumulating the histogram. A pixel with weight 0 contributes
            nothing but still serves as a neighbor for its neighbors.

    Returns:
        Local Ternary Pattern features and histogram.

    Raises:
        ValueError: If ``mask`` or ``weights`` is provided but its shape does not
            match ``gray_patch``.
    """
    codes_pos_raw, codes_neg_raw = ltp_codes(
        gray_patch,
        n_neighbors=n_neighbors,
        radius=radius,
        threshold=threshold,
        circular_period=circular_period,
    )

    codes_pos, n_bins_pos = encode_ltp_codes(codes_pos_raw, n_neighbors, method)
    codes_neg, n_bins_neg = encode_ltp_codes(codes_neg_raw, n_neighbors, method)

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != gray_patch.shape:
            raise ValueError(
                "`mask` shape must match `gray_patch` shape, got "
                f"{mask.shape} vs {gray_patch.shape}."
            )

    pos_values, pos_weights = _masked_values_and_weights(codes_pos, mask, weights)
    neg_values, neg_weights = _masked_values_and_weights(codes_neg, mask, weights)

    hist_pos = np.bincount(
        pos_values, weights=pos_weights, minlength=n_bins_pos
    ).astype(np.float32)
    hist_neg = np.bincount(
        neg_values, weights=neg_weights, minlength=n_bins_neg
    ).astype(np.float32)

    histogram = np.concatenate([hist_pos, hist_neg]).astype(np.float32, copy=False)

    return _normalize_histogram(histogram)


def local_binary_pattern_and_hist(
    gray_patch: np.ndarray,
    n_neighbors: int = 8,
    radius: float = 1.0,
    method: LTPEncoding = "ror",
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Local Binary Pattern features and histogram for a grayscale patch.

    This is the classic LBP of Ojala et al. (2002) and exists as the control
    condition for the LTP experiments: a single binary code (``neighbor >=
    center``) instead of the thresholded positive/negative pair, histogrammed with
    the same encoding, sampling geometry and normalization as
    :func:`local_ternary_pattern_and_hist`. The only difference is therefore the
    ternary dead zone and the split, which is exactly what the comparison isolates.

    Args:
        gray_patch: grayscale image patch.
        n_neighbors: Number of neighbors to consider in the circular neighborhood.
        radius: Radius of the neighborhood in pixels.
        method: Encoding scheme mapping raw codes to histogram bins, either
            ``"ror"`` (rotation invariant) or ``"uniform"`` (rotation-invariant
            uniform patterns).
        mask: Optional boolean array, same shape as ``gray_patch``, selecting
            which pixels contribute to the histogram, as in
            :func:`local_ternary_pattern_and_hist`.
        weights: Optional per-pixel weights, same shape as ``gray_patch``, as in
            :func:`local_ternary_pattern_and_hist`.

    Returns:
        The L1-normalized Local Binary Pattern histogram.

    Raises:
        ValueError: If ``mask`` or ``weights`` is provided but its shape does not
            match ``gray_patch``.
    """
    codes_raw = lbp_codes(gray_patch, n_neighbors=n_neighbors, radius=radius)
    codes, n_bins = encode_ltp_codes(codes_raw, n_neighbors, method)

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != gray_patch.shape:
            raise ValueError(
                "`mask` shape must match `gray_patch` shape, got "
                f"{mask.shape} vs {gray_patch.shape}."
            )

    values, pixel_weights = _masked_values_and_weights(codes, mask, weights)

    histogram = np.bincount(
        values, weights=pixel_weights, minlength=n_bins
    ).astype(np.float32)

    return _normalize_histogram(histogram)


def lbp_codes(
    gray_patch: np.ndarray,
    n_neighbors: int = 8,
    radius: float = 1.0,
) -> np.ndarray:
    """Compute raw Local Binary Pattern codes for a grayscale image patch.

    Each neighbor on the circular neighborhood contributes one bit, set when the
    neighbor is greater than or equal to the center pixel. Neighbors are sampled
    with the same bilinear scheme as :func:`ltp_codes`.

    Args:
        gray_patch: grayscale image patch.
        n_neighbors: Number of neighbors to consider in the circular neighborhood.
        radius: Radius of the neighborhood in pixels.

    Returns:
        Raw Local Binary Pattern codes, same shape as ``gray_patch``.

    Raises:
        ValueError: If `n_neighbors` is not positive, `radius` is not positive, or
            `gray_patch` is not 2D.
    """
    if n_neighbors <= 0:
        raise ValueError(f"`n_neighbors` must be positive, got {n_neighbors}.")
    if radius <= 0:
        raise ValueError(f"`radius` must be positive, got {radius}.")
    if gray_patch.ndim != 2:
        raise ValueError(
            "Must provide a 2D grayscale image patch, got shape", gray_patch.shape
        )

    h, w = gray_patch.shape
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    codes = np.zeros((h, w), dtype=np.uint32)

    # Sample the circular neighborhood, travelling clockwise (as in `ltp_codes`).
    for i in range(n_neighbors):
        theta = 2.0 * np.pi * i / n_neighbors
        dy = -radius * np.sin(theta)
        dx = radius * np.cos(theta)

        neighbor = bilinear_sample(gray_patch, yy + dy, xx + dx)
        codes |= (neighbor >= gray_patch).astype(np.uint32) << i

    return codes


def ltp_codes(
    gray_patch: np.ndarray,
    n_neighbors: int = 8,
    radius: float = 1.0,
    threshold: float = 5.0,
    circular_period: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Local Ternary Pattern features for a grayscale image patch.

    This implementation leverages the standard split-LTP formulation from Tan and
    Triggs (2010):
    - Positive pattern: neighbor >= center + threshold
    - Negative pattern: neighbor <= center - threshold

    Encoding makes use of the ROR rotation-invariant encoding scheme.

    The final feature vector is:
        concat(histogram(positive_codes), histogram(negative_codes))

    Args:
        gray_patch: grayscale image patch.
        n_neighbors: Number of neighbors to consider in the circular neighborhood.
        radius: Radius of the neighborhood in pixels.
        threshold: Threshold for the local ternary pattern. Must be strictly greater
            than 0 by definition: the threshold defines the "dead zone" around the
            center value within which neighbors are treated as equal. A threshold of
            0 removes this dead zone and degenerates the split-LTP into a more
            LBP-style code (a neighbor equal to the center would set both the
            positive and negative bits), so it is not allowed.
        circular_period: Period of the channel when it is angular rather than
            linear -- `HUE_PERIOD` for the rescaled hue channel, ``None`` (the
            default) for every ordinary intensity channel. When set, two things
            change, and both are needed: neighbors are interpolated around the
            circle (interpolating hue linearly would average 250 and 5 into 128,
            turning red into cyan), and the neighbor-minus-center difference is
            wrapped into `[-period/2, period/2)` before it is thresholded (so a
            step from 250 to 5 reads as +10 rather than -245). Without the wrap,
            smooth hue variation across the 0/255 boundary saturates both the
            positive and the negative code and the histogram degenerates to noise.
            Note that circular sampling interpolates the unit vector and reports
            its direction, which is the correct mean for an angle but is not the
            arithmetic mean of the four samples once they are widely separated. The
            circular and linear paths therefore differ slightly everywhere, not
            only at the wrap; the difference is negligible for locally smooth hue
            and total for hue that crosses the boundary.

    Returns:
        The positive and negative Local Ternary Pattern code maps.

    Raises:
        ValueError: If `n_neighbors` is not positive, `radius` is not positive,
            `threshold` is not positive, `circular_period` is not positive, or
            `gray_patch` is not 2D.
    """
    if n_neighbors <= 0:
        raise ValueError(f"`n_neighbors` must be positive, got {n_neighbors}.")
    if radius <= 0:
        raise ValueError(f"`radius` must be positive, got {radius}.")
    if threshold <= 0:
        raise ValueError(f"`threshold` must be > 0, got {threshold}.")
    if circular_period is not None and circular_period <= 0:
        raise ValueError(
            f"`circular_period` must be positive, got {circular_period}."
        )
    if gray_patch.ndim != 2:
        raise ValueError(
            "Must provide a 2D grayscale image patch, got shape", gray_patch.shape
        )

    h, w = gray_patch.shape
    # Use meshgrid to create a grid of coordinates that can be shifted in parallel
    # for each neighbor comparison.
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    codes_pos = np.zeros((h, w), dtype=np.uint32)
    codes_neg = np.zeros((h, w), dtype=np.uint32)

    if circular_period is not None:
        # Interpolating an angle directly averages across its wrap point, so the
        # channel is carried as a unit vector and interpolated component-wise. The
        # trig runs once here rather than once per neighbor.
        radians = np.asarray(gray_patch, dtype=np.float64) * (
            2.0 * np.pi / circular_period
        )
        cos_image = np.cos(radians)
        sin_image = np.sin(radians)

    # Sample the circular neighborhood, travelling clockwise.
    for i in range(n_neighbors):
        theta = 2.0 * np.pi * i / n_neighbors
        dy = -radius * np.sin(theta)
        dx = radius * np.cos(theta)

        # Use shift to determine all neighbor locations, then perform bilinear sampling
        # to get the neighbor value as the weighted average of the four nearest pixels.
        # This is useful for cases where the radius parameter does not land exactly on
        # pixel coordinates.
        if circular_period is None:
            neighbor = bilinear_sample(gray_patch, yy + dy, xx + dx)

            pos_bit = (neighbor >= (gray_patch + threshold)).astype(np.uint32)
            neg_bit = (neighbor <= (gray_patch - threshold)).astype(np.uint32)
        else:
            neighbor_angle = np.arctan2(
                bilinear_sample(sin_image, yy + dy, xx + dx),
                bilinear_sample(cos_image, yy + dy, xx + dx),
            )
            neighbor = neighbor_angle * (circular_period / (2.0 * np.pi))
            difference = wrap_to_period(neighbor - gray_patch, circular_period)

            pos_bit = (difference >= threshold).astype(np.uint32)
            neg_bit = (difference <= -threshold).astype(np.uint32)

        # For each pixel in the original patch shift the bit values left by i with <<
        # operator (equivalent to multiplying by 2^i). This ensures each neighbor's bit
        # value contributes uniquely to the final code. Then accumulate the bit values
        # using the bitwise OR operator.
        codes_pos |= pos_bit << i
        codes_neg |= neg_bit << i

    return codes_pos, codes_neg


@lru_cache(maxsize=None)
def _ror_look_up_table(n_neighbors: int) -> tuple[np.ndarray, int]:
    """Build the ROR rotation-invariant lookup table for a neighborhood size.

    The table depends only on `n_neighbors`, so it is built once and reused across
    every call to :func:`ror_encoding` rather than being rebuilt per observation. The
    returned array is read-only to keep the shared cache entry from being mutated by
    a caller.

    Args:
        n_neighbors: Number of neighbors in the circular neighborhood.

    Returns:
        Lookup table mapping each raw code to its dense rotation-invariant bin index,
        and the number of bins.
    """
    # Each code is an `n_neighbors`-bit pattern, so the value space spans every
    # integer in [0, 2**n_neighbors). `n_codes` is therefore the total number of
    # distinct raw codes the encoding must be able to handle.
    n_codes = 2**n_neighbors
    # `mask` has its lowest `n_neighbors` bits set to 1 (e.g. 0b1111 for 4
    # neighbors). Bitwise-ANDing with it discards any bits above bit n_neighbors-1,
    # keeping rotated values confined to the valid `n_neighbors`-bit range.
    mask = n_codes - 1
    # Lookup table mapping every possible raw code to its canonical (rotation
    # invariant) representative. Pre-allocated to length `n_codes` so each code's
    # canonical value can be stored at the index equal to the code itself.
    canonical = np.empty(n_codes, dtype=np.int32)

    # Build the canonical form for every possible code. The ROR (Rotate to the
    # minimum) scheme defines two codes as equivalent if one is a circular bit
    # rotation of the other; the canonical representative is the numerically
    # smallest value reachable by rotating the bit pattern. This is what makes the
    # final encoding invariant to rotation of the circular neighborhood.
    for code in range(n_codes):
        # `x` holds the current rotation of the bit pattern, starting from the
        # unrotated code.
        x = code
        # Track the smallest value seen across all rotations; initialized to the
        # code itself (the zero-rotation case).
        min_code = code
        # Apply each of the remaining `n_neighbors - 1` distinct circular
        # rotations. Together with the starting value these cover every rotation
        # of the pattern exactly once.
        for _ in range(1, n_neighbors):
            # Perform a one-bit circular right rotation of the `n_neighbors`-bit
            # value:
            #   `x >> 1` shifts every bit one position toward the least significant
            #       end, dropping the old bit 0.
            #   `(x & 1) << (n_neighbors - 1)` takes that dropped bit 0 and wraps it
            #       around into the most significant bit position.
            #   The `|` merges the shifted body with the wrapped-around bit, and the
            #       `& mask` clears anything above the valid bit range.
            x = ((x >> 1) | ((x & 1) << (n_neighbors - 1))) & mask
            # Keep the minimum over all rotations encountered so far.
            min_code = min(min_code, x)
        # Store the canonical (minimum-rotation) representative for this code.
        canonical[code] = min_code

    # The distinct canonical values are the actual rotation-invariant equivalence
    # classes. `np.unique` returns them sorted, giving a stable, deterministic
    # ordering of the classes.
    unique_vals = np.unique(canonical)
    # Map each canonical value to a compact, contiguous bin index in [0, n_bins).
    # This compresses the sparse canonical values down to a dense range suitable
    # for histogramming.
    remap = {old: new for new, old in enumerate(unique_vals)}
    # Compose the two mappings (raw code -> canonical value -> dense bin index)
    # into a single lookup table indexed directly by raw code value.
    look_up_table = np.array([remap[v] for v in canonical], dtype=np.int32)
    look_up_table.flags.writeable = False
    # The number of distinct rotation-invariant classes is the number of output
    # bins the encoding produces.
    n_bins = len(unique_vals)

    return look_up_table, n_bins


def ror_encoding(codes: np.ndarray, n_neighbors: int) -> tuple[np.ndarray, int]:
    """Encode codes using the ROR rotation-invariant encoding scheme.

    Args:
        codes: Codes to encode.
        n_neighbors: Number of neighbors to consider in the circular neighborhood.

    Returns:
        Encoded codes and number of bins.

    Raises:
        ValueError: If the max value of codes exceeds the number of codes.
    """
    look_up_table, n_bins = _ror_look_up_table(n_neighbors)

    # Defensive check: a code value at or above `n_codes` would require more than
    # `n_neighbors` bits and cannot be indexed into the lookup table, so reject it.
    n_codes = 2**n_neighbors
    if codes.max() >= n_codes:
        raise ValueError(
            f"Max code value {codes.max()} exceeds the number of codes {n_codes}"
        )

    # Apply the lookup table to the input codes via fancy indexing, translating
    # every raw code into its dense rotation-invariant bin index in one vectorized
    # operation.
    encoded = look_up_table[codes.astype(np.int32, copy=False)]

    return encoded, n_bins


def uniform_encoding(codes: np.ndarray, n_neighbors: int) -> tuple[np.ndarray, int]:
    """Encode codes using the rotation-invariant uniform-pattern scheme.

    A code is "uniform" if its circular bit pattern contains at most two
    0<->1 transitions, i.e. it consists of a single contiguous (possibly
    wrapping) run of ones. Uniform patterns are the texturally meaningful
    primitives (spots, flat regions, edges, corners); all non-uniform patterns
    are lumped into a single bin.

    Like :func:`ror_encoding`, this scheme is rotation invariant: it applies the
    ROR (rotate-to-minimum) equivalence so that a uniform pattern and every
    circular rotation of it map to the same bin. Because a uniform pattern is a
    single run of ones, its rotation-invariant class is fully determined by the
    number of ones it contains, so the run-start position is discarded. The bin
    layout is fixed for a given ``n_neighbors`` (it is built over every possible
    code, independent of the input), which keeps histograms produced from
    different patches mutually comparable.

    For ``p = n_neighbors`` the bins are laid out as:
        - bins ``0 .. p``: uniform patterns, indexed by their number of ones
          (bin 0 is all-zeros, bin ``p`` is all-ones),
        - bin ``p + 1`` (the last bin): all non-uniform patterns,
    for a total of ``p + 2`` bins.

    Args:
        codes: Codes to encode. Values must be in ``[0, 2**n_neighbors)``.
        n_neighbors: Number of neighbors in the circular neighborhood.

    Returns:
        Encoded codes (same shape as ``codes``) and the number of bins.

    Raises:
        ValueError: If the max value of ``codes`` exceeds the number of codes.
    """
    look_up_table, n_bins = _uniform_look_up_table(n_neighbors)

    n_codes = 1 << n_neighbors
    if codes.size and int(codes.max()) >= n_codes:
        raise ValueError(
            f"Max code value {int(codes.max())} exceeds the number of codes {n_codes}"
        )

    encoded = look_up_table[codes.astype(np.int64, copy=False)]

    return encoded, n_bins


@lru_cache(maxsize=None)
def _uniform_look_up_table(n_neighbors: int) -> tuple[np.ndarray, int]:
    """Build the uniform-pattern lookup table for a neighborhood size.

    The bin layout depends only on `n_neighbors` (see :func:`uniform_encoding` for
    the layout), so it is built once and reused across observations. The returned
    array is read-only to keep the shared cache entry from being mutated by a caller.

    Args:
        n_neighbors: Number of neighbors in the circular neighborhood.

    Returns:
        Lookup table mapping each raw code to its uniform-pattern bin index, and the
        number of bins.
    """
    p = n_neighbors
    n_codes = 1 << p

    # Uniform patterns collapse (via ROR rotation invariance) onto their number
    # of ones, which ranges over 0..p, giving p+1 uniform bins. All non-uniform
    # patterns share the final bin.
    n_bins = p + 2
    non_uniform_bin = n_bins - 1

    bit_positions = np.arange(p)
    look_up_table = np.empty(n_codes, dtype=np.int32)
    for code in range(n_codes):
        # Unpack the code into its `p` bits (bit i corresponds to neighbor i,
        # matching the convention used in `ltp_codes`).
        bits = (code >> bit_positions) & 1
        # Count circular 0<->1 transitions; <= 2 means a single run of ones.
        transitions = int(np.count_nonzero(bits != np.roll(bits, -1)))
        ones = int(bits.sum())
        if transitions > 2:
            look_up_table[code] = non_uniform_bin
        else:
            # A uniform pattern is a single run of ones, so every circular
            # rotation of it (and thus every run-start position) has the same
            # number of ones. Indexing by the number of ones makes the encoding
            # rotation invariant, matching the ROR equivalence used by
            # `ror_encoding`.
            look_up_table[code] = ones

    look_up_table.flags.writeable = False

    return look_up_table, n_bins


def encode_ltp_codes(
    codes: np.ndarray, n_neighbors: int, method: LTPEncoding = "ror"
) -> tuple[np.ndarray, int]:
    """Encode raw LTP codes into histogram bins using the requested scheme.

    Args:
        codes: Raw LTP codes.
        n_neighbors: Number of neighbors in the circular neighborhood.
        method: Either ``"ror"`` (rotation invariant) or ``"uniform"``
            (rotation-invariant uniform patterns).

    Returns:
        Encoded codes (same shape as ``codes``) and the number of bins.

    Raises:
        ValueError: If ``method`` is not a supported encoding scheme.
    """
    if method == "ror":
        return ror_encoding(codes, n_neighbors=n_neighbors)
    if method == "uniform":
        return uniform_encoding(codes, n_neighbors=n_neighbors)
    raise ValueError(
        f"Unknown LTP encoding method {method!r}; use 'ror' or 'uniform'."
    )


def bilinear_sample(image: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Sample image at floating-point coordinates using bilinear interpolation.

    Uses scipy.ndimage.map_coordinates. Coordinates outside the image are clipped to
    the nearest valid boundary.

    Args:
        image: Image to sample.
        y: Y coordinates (row) to sample.
        x: X coordinates (column) to sample.

    Returns:
        Sampled image values.
    """
    return map_coordinates(
        image,
        np.stack([y, x]),  # shape (2, N) -- row coords, then col coords
        order=1,  # order=1 => bilinear
        mode="nearest",  # clip out-of-bounds to nearest edge
    )


def arc_from_projection(
    tangent_projection: float,
    curvature: float,
    threshold: float = FLAT_THRESHOLD,
) -> float:
    """Correct displacement to true arc length on a curved surface.

    When a sensor moves along a curved surface, the straight-line displacement
    measured in the tangent plane underestimates the true distance traveled
    along the curve. This function corrects that by converting the displacement
    projection back to the actual arc length.

    The correction assumes that the surface is locally a circle. This approximation
    holds well when curvature is approximately constant over the displacement,
    but is inaccurate for surfaces with rapidly varying curvature.

    The relationship between arc length and its tangent-plane projection on a
    circle of curvature k is:

        tangent_projection = sin(k * arc_length) / k
        arc_length        = arcsin(k * tangent_projection) / k

    Reference:
        Do Carmo, M.P. "Differential Geometry of Curves and Surfaces",
        2nd ed., Dover, 2016, Section 3-2.

    Note:
        The formula works for both convex and concave surfaces because the
        arc-to-projection geometry on a circle is the same regardless of the sign
        of curvature.

    Args:
        tangent_projection: Signed displacement component projected onto a
            tangent-plane basis direction.
        curvature: Normal curvature along the basis direction (from Euler's
            formula). May be positive (convex) or negative (concave).
        threshold: Skip correction when |k * p| < threshold (the flat
            approximation is already accurate).

    Returns:
        Estimated signed arc length. Returns tangent_projection unchanged if
        |k * p| < threshold (arc-chord difference is negligible) or
        |k * p| >= 1.0 (arcsin domain guard).
    """
    abs_k = abs(curvature)
    abs_p = abs(tangent_projection)
    kp = abs_k * abs_p

    if kp < threshold:
        # When |k * p| < 0.001, the difference in arcsin(k*p) and k*p
        # is negligible and no arc-length correction is needed
        return tangent_projection

    if kp >= 1.0:
        # |k * p| >= 1.0 means the chord length p is greater than the radius of
        # curvature, i.e. we move beyond the most extreme visible point of the surface,
        # assuming uniform curvature. Either we are on a different surface, or the
        # curvature is not uniform (the surface curves back), and the system will
        # underestimate 2D distance traveled. The higher-level solution is a policy
        # that takes smaller steps in 3D space to better estimate movements in 2D space.
        logger.warning(
            "Arc correction skipped: |k*p| = %.4f >= 1.0 "
            "(tangent_projection=%.6f, curvature=%.6f)",
            kp,
            tangent_projection,
            curvature,
        )
        return tangent_projection

    arc_length = np.arcsin(kp) / abs_k
    return float(np.copysign(arc_length, tangent_projection))


def is_unit_vector(vector: ArrayLike, tolerance: float = 1e-6) -> bool:
    return np.allclose(np.linalg.norm(vector), 1.0, atol=tolerance)


def is_coplanar(
    basis_1: ArrayLike, basis_2: ArrayLike, vector: ArrayLike, tolerance: float = 1e-6
) -> bool:
    plane_normal = np.cross(basis_1, basis_2)
    out_of_plane_magnitude = abs(np.dot(vector, plane_normal))
    return np.allclose(out_of_plane_magnitude, 0.0, atol=tolerance)


def directional_curvature(
    movement_direction: ArrayLike,
    k1: float,
    k2: float,
    pc1_dir: np.ndarray,
    pc2_dir: np.ndarray,
) -> float:
    """Compute normal curvature in a given direction via Euler's curvature formula.

    Returns the scalar normal curvature of the surface along `movement_direction`,
    given the two principal curvatures and their directions.

    k(theta) = k1 * cos^2(theta) + k2 * sin^2(theta)

    where theta is the angle between `movement_direction` and `pc1_dir`.

    This formula is only valid when `pc1_dir` and `pc2_dir` are the principal
    curvature directions and not for arbitrary orthonormal vectors.

    Reference: Weisstein, Eric W. "Euler Curvature Formula." MathWorld.
    https://mathworld.wolfram.com/EulerCurvatureFormula.html

    Args:
        movement_direction: Direction vector (will be normalized).
        k1: First principal curvature (corresponds to pc1_dir).
        k2: Second principal curvature (corresponds to pc2_dir).
        pc1_dir: First principal curvature direction (unit vector in tangent plane).
        pc2_dir: Second principal curvature direction (unit vector in tangent plane).

    Returns:
        Normal curvature in the given direction.

    Raises:
        ValueError: If pc1_dir and pc2_dir are not unit vectors, or if
            movement_direction does not lie in the plane spanned by pc1_dir
            and pc2_dir.
    """
    if not (is_unit_vector(pc1_dir) and is_unit_vector(pc2_dir)):
        raise ValueError("The pc1_dir and pc2_dir must be unit vectors.")

    if np.allclose(np.linalg.norm(movement_direction), 0.0):
        return 0.0

    move_hat = normalize(movement_direction)

    if not is_coplanar(pc1_dir, pc2_dir, move_hat):
        raise ValueError(
            "The movement_direction must lie in the plane of pc1_dir and pc2_dir."
        )

    cos_theta_squared = np.dot(move_hat, pc1_dir) ** 2
    sin_theta_squared = 1.0 - cos_theta_squared
    return k1 * cos_theta_squared + k2 * sin_theta_squared


def arc_length_corrected_displacement(
    du: float,
    dv: float,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    principal_curvatures: np.ndarray,
    curvature_pose_vectors: np.ndarray,
) -> tuple[float, float]:
    """Convert chord-length displacements to arc-length along each basis axis.

    Uses Euler's formula to find the normal curvature in each basis direction,
    then corrects the flat-plane displacement to the corresponding arc length.

    Args:
        du: Displacement along basis_u (chord length).
        dv: Displacement along basis_v (chord length).
        basis_u: First tangent-frame basis vector.
        basis_v: Second tangent-frame basis vector.
        principal_curvatures: Array [k1, k2] of principal curvature magnitudes.
        curvature_pose_vectors: Pose matrix whose rows [1] and [2] are the
            principal curvature directions.

    Returns:
        (arc_u, arc_v): Arc-length-corrected displacements.
    """
    k_u = directional_curvature(
        basis_u,
        principal_curvatures[0],
        principal_curvatures[1],
        curvature_pose_vectors[1],
        curvature_pose_vectors[2],
    )
    k_v = directional_curvature(
        basis_v,
        principal_curvatures[0],
        principal_curvatures[1],
        curvature_pose_vectors[1],
        curvature_pose_vectors[2],
    )
    return (
        arc_from_projection(du, k_u),
        arc_from_projection(dv, k_v),
    )


def surface_normal_naive(point_cloud, patch_radius_frac=2.5):
    """Estimate surface normal.

    This is a very simplified alternative to open3d's estimate_normals where we
    make use of several assumptions specific to our case:
    - we know which locations are neighboring locations from the camera patch
      arrangement
    - we only need the surface normal at the center of the patch

    TODO: Calculate surface normal from multiple points at different distances (tan_len
          values) and then take the average of them. Test if this improves robustness
          to raw sensor noise.

    Args:
        point_cloud: List of 3D coordinates with flags indicating whether each
            point lies on the object. Shape = [n, 4].
        patch_radius_frac: Fraction of observation size to use for SN calculation.
            Default of 2.5 means that we look half_obs_dim//2.5 to the left, right, up
            and down. With a resolution of 64x64 that would be 12 pixels. The
            calculated tan_len (in this example 12) describes the distance of pixels
            used to span up the two tangent vectors to calculate the surface normals.
            These two vectors are then used to calculate the surface normal by taking
            the cross product. If we set tan_len to a larger value, the surface normal
            is more influenced by the global shape of the patch.

    Returns:
        norm: Estimated surface normal at the center of the patch.
        valid_sn: Boolean indicating whether the surface normal was valid (True by
            default); an invalid surface normal means there were not enough points in
            the patch to make any estimate of the surface normal.
    """
    obs_dim = int(np.sqrt(point_cloud.shape[0]))
    half_obs_dim = obs_dim // 2
    center_id = half_obs_dim + obs_dim * half_obs_dim
    assert patch_radius_frac > 1, "patch_radius_frac needs to be > 1"
    tan_len = int(half_obs_dim // patch_radius_frac)
    found_surface_normal = False
    valid_sn = True
    while not found_surface_normal:
        center_id_up = half_obs_dim + obs_dim * (half_obs_dim - tan_len)
        center_id_down = half_obs_dim + obs_dim * (half_obs_dim + tan_len)

        vecup = point_cloud[center_id_up, :3] - point_cloud[center_id, :3]
        vecdown = point_cloud[center_id_down, :3] - point_cloud[center_id, :3]
        vecright = point_cloud[center_id + tan_len, :3] - point_cloud[center_id, :3]
        vecleft = point_cloud[center_id - tan_len, :3] - point_cloud[center_id, :3]

        vecup_norm = normalize(vecup)
        vecdown_norm = normalize(vecdown)
        vecright_norm = normalize(vecright)
        vecleft_norm = normalize(vecleft)

        # Check if tan_len up and right land on the object and calculate the
        # surface normal from those
        norm1, norm2 = None, None
        if (point_cloud[center_id_up, 3] > 0) and (
            point_cloud[center_id + tan_len, 3] > 0
        ):
            norm1 = -np.cross(vecup_norm, vecright_norm)
        # Check if tan_len down and left land on the object and calculate the
        # surface normal from those
        if (point_cloud[center_id_down, 3] > 0) and (
            point_cloud[center_id - tan_len, 3] > 0
        ):
            norm2 = -np.cross(vecdown_norm, vecleft_norm)

        # If any of the surrounding points were not on the object only use one sn.
        if norm1 is None:
            norm1 = norm2
        if norm2 is None:
            norm2 = norm1
        if norm1 is None and norm2 is None:
            # Try the opposite
            if (point_cloud[center_id_up, 3] > 0) and (
                point_cloud[center_id - tan_len, 3] > 0
            ):
                norm1 = np.cross(vecup_norm, vecleft_norm)

            # Check if tan_len down and left land on the object and calculate
            # the surface normal from those

            if (point_cloud[center_id_down, 3] > 0) and (
                point_cloud[center_id + tan_len, 3] > 0
            ):
                norm2 = np.cross(vecdown_norm, vecright_norm)
            if norm1 is None:
                norm1 = norm2
            if norm2 is None:
                norm2 = norm1
        if norm1 is not None:
            found_surface_normal = True
        else:
            # If none of the combinations worked, 3/4 of the points are off the object,
            # So try a smaller tan_len
            tan_len = tan_len // 2
            if tan_len < 1:
                norm1 = norm2 = np.array([0.0, 0.0, 1.0])
                valid_sn = False
                found_surface_normal = True
    norm = np.mean([norm1, norm2], axis=0)
    # Norm = np.cross(vec1_norm, vec2_norm)
    norm = normalize(norm)

    return norm, valid_sn


def surface_normal_ordinary_least_squares(
    sensor_frame_data, cam_to_world, center_id, neighbor_patch_frac=3.2
):
    """Extracts the surface normal direction from a noisy point cloud.

    Uses ordinary least-squares fitting with error minimization along the view
    direction.

    Args:
        sensor_frame_data: Point cloud in sensor coordinates (assumes the full
            patch is provided, i.e., no preliminary filtering of off-object points).
        cam_to_world: Matrix defining the sensor-to-world frame transformation.
        center_id: ID of the center point in the point cloud.
        neighbor_patch_frac: Fraction of the patch width that defines the
            local neighborhood within which to perform the least-squares fitting.

    Returns:
        surface_normal: Estimated surface normal at the center of the patch.
        valid_sn: Boolean indicating whether the surface normal was valid; defaults
            to True. An invalid surface normal means there were not enough points in
            the patch to make any estimate of the surface normal.
    """
    point_cloud = sensor_frame_data.copy()
    # Make sure that patch center is on the object
    if point_cloud[center_id, 3] > 0:
        # Define local neighborhood for least-squares fitting
        # Only use neighbors that lie on an object to extract surface normals
        neighbors_on_obj = center_neighbors(point_cloud, center_id, neighbor_patch_frac)

        # Solve linear least-square regression: X^{T}X w = X^{T}y <==> Aw = b
        x_mat = neighbors_on_obj.copy()
        x_mat[:, 2] = np.ones((neighbors_on_obj.shape[0],))
        y = neighbors_on_obj[:, 2]
        a_mat = np.matmul(x_mat.T, x_mat)
        b = np.matmul(x_mat.T, y)

        valid_sn = True
        if non_singular_mat(a_mat):
            w = np.linalg.solve(a_mat, b)

            # Compute surface normal from fitted weights and normalize it
            surface_normal = np.ones((3,))
            surface_normal[:2] = -w[:2].copy()
            surface_normal = normalize(surface_normal)

            # Make sure surface normal points upwards
            if surface_normal[2] < 0:
                surface_normal *= -1

            # Express surface normal back to world coordinate frame
            surface_normal = np.matmul(cam_to_world[:3, :3], surface_normal)

        else:  # Not enough point to compute
            surface_normal = np.array([0.0, 0.0, 1.0])
            valid_sn = False
            logger.debug("Warning : Singular matrix encountered in get_surface_normal!")

    # Patch center does not lie on an object
    else:
        surface_normal = np.array([0.0, 0.0, 1.0])
        valid_sn = False
        logger.debug("Warning : Patch center does not lie on an object!")

    return surface_normal, valid_sn


def surface_normal_total_least_squares(
    point_cloud_base, center_id, view_dir, neighbor_patch_frac=3.2
):
    """Extracts the surface normal direction from a noisy point-cloud.

    Uses total least-squares fitting. Error minimization is independent of the view
    direction.

    Args:
        point_cloud_base: Point cloud in world coordinates (assumes the full
            patch is provided, i.e., no preliminary filtering of off-object points).
        center_id: ID of the center point in the point cloud.
        view_dir: Viewing direction used to adjust the sign of the estimated
            surface normal.
        neighbor_patch_frac: Fraction of the patch width that defines the
            local neighborhood within which to perform the least-squares fitting.

    Returns:
        norm: Estimated surface normal at the center of the patch.
        valid_sn: Boolean indicating whether the surface normal was valid; defaults
            to True. An invalid surface normal means there were not enough points in
            the patch to make any estimate of the surface normal.
    """
    point_cloud = point_cloud_base.copy()
    # Make sure that patch center is on the object
    if point_cloud[center_id, 3] > 0:
        # Define local neighborhood for least-squares fitting
        # Only use neighbors that lie on an object to extract surface normals
        neighbors_on_obj = center_neighbors(point_cloud, center_id, neighbor_patch_frac)

        # Compute matrix M and p_mean for TLS regression
        n_points = neighbors_on_obj.shape[0]
        x_mat = neighbors_on_obj.copy()
        p_mean = 1 / n_points * np.mean(x_mat, axis=0, keepdims=True).T
        m_mat = 1 / n_points * np.matmul(x_mat.T, x_mat) - np.matmul(p_mean, p_mean.T)

        try:
            # Find eigenvector of M with the minimum eigenvalue
            eig_val, eig_vec = np.linalg.eig(m_mat)
            # m_mat is a covariance matrix, so its eigenvalues are real; when two
            # are nearly equal, round-off can return them as a complex pair.
            complex_result = np.iscomplexobj(eig_val)
            if complex_result:
                eig_val, eig_vec = eig_val.real, eig_vec.real
            n_dir = eig_vec[:, np.argmin(eig_val)]
            if complex_result:
                n_dir = n_dir / np.linalg.norm(n_dir)
            valid_sn = True

            # Align SN with viewing direction
            if np.dot(view_dir, n_dir) < 0:
                n_dir *= -1
        except np.linalg.LinAlgError:
            n_dir = np.array([0.0, 0.0, 1.0])
            valid_sn = False
            logger.debug(
                "Warning : Non-diagonalizable matrix for surface normal estimation!"
            )

    # Patch center does not lie on an object
    else:
        n_dir = np.array([0.0, 0.0, 1.0])
        valid_sn = False
        logger.debug("Warning : Patch center does not lie on an object!")

    return n_dir, valid_sn


# Old implementation for principal curvature extraction; refer to the
# Review the get_principal_curvatures() function for the new implementation.
def curvature_at_point(point_cloud, center_id, normal):
    """Compute principal curvatures from a point cloud.

    Computes the two principal curvatures of a 2D surface and the corresponding
    principal directions.

    Args:
        point_cloud: Point cloud (2D numpy array) on which the local surface is
            approximated.
        center_id: Center point around which the local curvature is estimated.
        normal: Surface normal at the center point.

    Returns:
        k1: First principal curvature.
        k2: Second principal curvature.
        dir1: First principal direction.
        dir2: Second principal direction.
    """
    if point_cloud[center_id, 3] > 0:
        on_obj = point_cloud[:, 3] > 0
        adjusted_center_id = sum(on_obj[:center_id])
        point_cloud = point_cloud[on_obj, :3]
        # Step 1) project point coordinates onto local reference frame computed based
        # On the normal:

        # Get local reference frame (ev,fv,nv) at x:
        nv = normalize(normal)  # In case normal is not normalized

        # Find two directions ev and fv orthogonal to nv:
        e = np.zeros(3)

        if abs(nv[0]) < 0.5:
            e[0] = 1
        elif abs(nv[1]) < 0.5:
            e[1] = 1
        else:
            e[2] = 1

        f = np.cross(nv, e)
        fv = normalize(f)
        ev = np.cross(fv, nv)

        x = point_cloud[adjusted_center_id]
        dx = point_cloud - x  # Our point x is the origin of the local reference frame

        # Compute projections:
        u = np.dot(dx, ev)
        v = np.dot(dx, fv)
        w = np.dot(dx, nv)

        # Step 2) do least-squares fit to get the parameters of the quadratic form
        # Quadratic form: w=a*u*u+b*v*v+c*u*v+d*u+e*v:
        data = np.zeros((len(point_cloud), 5))

        data[:, 0] = np.multiply(u, u)
        data[:, 1] = np.multiply(v, v)
        data[:, 2] = np.multiply(u, v)
        data[:, 3] = u
        data[:, 4] = v

        beta = np.dot(np.transpose(data), w)
        a = np.dot(np.transpose(data), data)

        # Rarely, "a" can be singular, causing numpy to throw an error.
        # This appears to be caused by the surface-agent gathering observations that
        # are largely off the object, but not entirely (e.g. <25% visible), resulting
        # in a system with insufficient data to be solvable.
        if non_singular_mat(a):
            params = np.linalg.solve(a, beta)

            # Step 3) compute 1st and 2nd fundamental forms guv and buv:
            guv = np.zeros((2, 2))
            guv[0, 0] = 1 + params[3] * params[3]
            guv[0, 1] = params[3] * params[4]
            guv[1, 0] = guv[0, 1]
            guv[1, 1] = 1 + params[4] * params[4]

            buv = np.zeros((2, 2))
            buv[0, 0] = 2 * params[0]
            buv[0, 1] = params[2]
            buv[1, 0] = buv[0, 1]
            buv[1, 1] = 2 * params[1]

            # Step 4) compute the principle curvatures and directions:
            # TODO: here convex PCs are negative but I think they should be positive
            m = np.linalg.inv(guv).dot(buv)
            eigval, eigvec = np.linalg.eig(m)
            # m = inv(guv) @ buv is similar to a symmetric matrix, so its eigenvalues
            # are real; when the two curvatures are nearly equal, round-off can
            # return them with tiny imaginary parts, which break float conversion
            # downstream.
            if np.iscomplexobj(eigval):
                eigval, eigvec = eigval.real, eigvec.real
            idx = eigval.argsort()[::-1]
            eigval_sorted = eigval[idx]
            eigvec_sorted = eigvec[:, idx]

            k1 = eigval_sorted[0]
            k2 = eigval_sorted[1]

            # TODO: sometimes dir1 and dir2 are not orthogonal, why?
            # Principal directions in the same coordinate frame as points:
            dir1 = eigvec_sorted[0, 0] * ev + eigvec_sorted[1, 0] * fv
            dir2 = eigvec_sorted[0, 1] * ev + eigvec_sorted[1, 1] * fv
            if get_right_hand_angle(dir1, dir2, nv) < 0:
                # Always have dir2 point to the righthand side of dir1
                dir2 = -dir2

            valid_pc = True

        else:
            k1, k2, dir1, dir2 = 0, 0, [0, 0, 0], [0, 0, 0]
            valid_pc = False
            logger.debug(
                "Warning : Singular matrix encountered in get-curvature-at-point!"
            )

    else:
        k1, k2, dir1, dir2 = 0, 0, [0, 0, 0], [0, 0, 0]
        valid_pc = False

    return k1, k2, dir1, dir2, valid_pc


def principal_curvatures(
    point_cloud_base,
    center_id,
    n_dir,
    neighbor_patch_frac=2.13,
    weighted=True,
    fit_intercept=True,
):
    """Compute principal curvatures from a point cloud.

    Computes the two principal curvatures of a 2D surface and the corresponding
    principal directions.

    Args:
        point_cloud_base: Point cloud (2D numpy array) based on which the 2D
            surface is approximated.
        center_id: Center point around which the local curvature is estimated.
        n_dir: Surface normal at the center point.
        neighbor_patch_frac: Fraction of the patch width that defines the standard
            deviation of the Gaussian distribution used to sample the weights;
            this defines a local neighborhood for principal curvature computation.
        weighted: Boolean flag that determines if regression is weighted.
            The weighting scheme is defined in :func:`weight_matrix`.
        fit_intercept: Boolean flag that determines whether to fit an intercept
            term for the regression.

    Returns:
        k1: First principal curvature.
        k2: Second principal curvature.
        dir1: First principal direction.
        dir2: Second principal direction.
    """
    point_cloud = point_cloud_base.copy()
    if point_cloud[center_id, 3] > 0:
        # Make sure point positions are expressed relative to the center point
        point_cloud[:, :3] -= point_cloud[center_id, :3]

        # Filter out points that are not on the object
        on_obj = point_cloud[:, 3] > 0
        point_cloud = point_cloud[on_obj, :3]

        # Find two directions u_dir and v_dir orthogonal to surface normal (n_dir):
        # If n_dir's z coef is 0 then normal is pointing in (x,y) plane
        u_dir = (
            np.array([1.0, 0.0, -n_dir[0] / n_dir[2]])
            if n_dir[2]
            else np.array([0.0, 0.0, 1.0])
        )
        u_dir /= np.linalg.norm(u_dir)
        v_dir = np.cross(n_dir, u_dir)
        v_dir /= np.linalg.norm(v_dir)

        # Project point coordinates onto local reference frame
        u = np.matmul(point_cloud, u_dir)
        v = np.matmul(point_cloud, v_dir)
        n = np.matmul(point_cloud, n_dir)

        # Compute the basis functions (features) for quadratic regression (only
        # Fit the intercept if fit_intercept = True)
        # Quadratic equation: n = a * u^2 + b * v^2 + c * u * v + d * u + e * v (+ d)
        n_features = 6 if fit_intercept else 5
        x_mat = np.zeros((len(point_cloud), n_features))
        x_mat[:, 0] = np.multiply(u, u)
        x_mat[:, 1] = np.multiply(v, v)
        x_mat[:, 2] = np.multiply(u, v)
        x_mat[:, 3] = u
        x_mat[:, 4] = v
        if fit_intercept:
            x_mat[:, 5] = np.ones(u.shape)

        # Quadratic regression comes down to solving a linear system: A * u = b
        # Expressions for A and b differ depending on if regression is weighted.
        if weighted:
            # Compute the weights for weighted least-square regression
            n_points = on_obj.shape[0]
            weights = weight_matrix(
                n_points, center_id, neighbor_patch_frac=neighbor_patch_frac
            )
            weights = weights[on_obj, :]  # Filter off-object points

            # Extract matrices for weighted least-squares regression.
            # A = X.T * W * X and b = X.T * W * n
            a_mat = np.matmul(x_mat.T, np.multiply(weights, x_mat))
            b = np.matmul(x_mat.T, np.multiply(weights, n[:, np.newaxis]))
        else:
            # Extract matrices for non-weighted least-squares regression.
            # A = X.T * X and b = X.T * n
            a_mat = np.matmul(x_mat.T, x_mat)
            b = np.matmul(x_mat.T, n[:, np.newaxis])

        # Rarely, "a" can be singular, causing numpy to throw an error.
        # This appears to be caused by the touch-sensor gathering observations that
        # are largely off the object, but not entirely (e.g. <25% visible), resulting
        # in a system with insufficient data to be solvable.
        if non_singular_mat(a_mat):
            # Step 2) do least-squares fit to get the parameters of the quadratic form
            params = np.linalg.solve(a_mat, b)

            # Step 3) compute 1st and 2nd fundamental forms guv and buv:
            # TODO: Extract improved surface normal estimate from fitted curve
            guv = np.zeros((2, 2))
            guv[0, 0] = 1 + params[3] * params[3]
            guv[0, 1] = params[3] * params[4]
            guv[1, 0] = guv[0, 1]
            guv[1, 1] = 1 + params[4] * params[4]

            buv = np.zeros((2, 2))
            buv[0, 0] = 2 * params[0]
            buv[0, 1] = params[2]
            buv[1, 0] = buv[0, 1]
            buv[1, 1] = 2 * params[1]

            # Step 4) compute the principle curvatures and directions:
            # TODO: here convex PCs are negative but I think they should be positive
            m = np.linalg.inv(guv).dot(buv)
            eigval, eigvec = np.linalg.eig(m)
            # m = inv(guv) @ buv is similar to a symmetric matrix, so its eigenvalues
            # are real; when the two curvatures are nearly equal, round-off can
            # return them with tiny imaginary parts, which break float conversion
            # downstream.
            if np.iscomplexobj(eigval):
                eigval, eigvec = eigval.real, eigvec.real
            idx = eigval.argsort()[::-1]
            eigval_sorted = eigval[idx]
            eigvec_sorted = eigvec[:, idx]

            k1 = eigval_sorted[0]
            k2 = eigval_sorted[1]

            # TODO: sometimes dir1 and dir2 are not orthogonal, why?
            # Principal directions in the same coordinate frame as points:
            pc1_dir = eigvec_sorted[0, 0] * u_dir + eigvec_sorted[1, 0] * v_dir
            pc2_dir = eigvec_sorted[0, 1] * u_dir + eigvec_sorted[1, 1] * v_dir
            if get_right_hand_angle(pc1_dir, pc2_dir, n_dir) < 0:
                # Always have dir2 point to the righthand side of dir1
                pc2_dir = -pc2_dir
            valid_pc = True

        else:
            k1, k2, pc1_dir, pc2_dir = 0, 0, [0, 0, 0], [0, 0, 0]
            valid_pc = False
            logger.debug(
                "Warning : Singular matrix encountered in get-curvature-at-point!"
            )

    else:
        k1, k2, pc1_dir, pc2_dir = 0, 0, [0, 0, 0], [0, 0, 0]
        valid_pc = False

    return k1, k2, pc1_dir, pc2_dir, valid_pc


def center_neighbors(point_cloud, center_id, neighbor_patch_frac):
    """Get neighbors within a given neighborhood of the patch center.

    Returns:
        Locations and semantic IDs of all points within a given neighborhood of the
        patch center that lie on an object.
    """
    # Set patch center as origin of coordinate frame
    point_cloud[:, :3] -= point_cloud[center_id, :3]

    # Extract high-level parameters
    n_points = point_cloud.shape[0]
    patch_width = int(np.sqrt(n_points))
    neighbor_radius = patch_width / neighbor_patch_frac

    # Compute pixel distances to patch center (in pixel space).
    dist_to_center = pixel_dist_to_center(n_points, patch_width, center_id)

    # Use distances to define local neighborhood.
    is_neighbor = dist_to_center <= neighbor_radius
    neighbors_idx = is_neighbor.reshape((n_points,))
    neighbors = point_cloud[neighbors_idx, :]

    # Filter out points that do not lie on an object
    return neighbors[neighbors[:, 3] > 0, :3]


def weight_matrix(n_points, center_id, neighbor_patch_frac=2.13):
    """Extract individual pixel weights for least-squares fitting.

    Each pixel weight is sampled from a Gaussian distribution based on its distance
    to the patch center.

    Args:
        n_points: Total number of points in the full RGB-D square patch.
        center_id: ID of the center point in the point cloud.
        neighbor_patch_frac: Fraction of the patch width that defines the standard
            deviation of the Gaussian distribution used to sample the weights.

    Returns:
        Diagonal weight matrix of shape (n_points, 1).
    """
    # Extract center and all its neighbors
    patch_width = int(np.sqrt(n_points))
    sigma = patch_width / neighbor_patch_frac

    # Compute pixel distances to patch center (in pixel space).
    dist_to_center = pixel_dist_to_center(n_points, patch_width, center_id)

    # Compute weight matrix based on those distances
    w_coefs = (
        1.0
        / (np.sqrt(2 * np.pi) * sigma)
        * np.exp(-np.square(dist_to_center) / (2 * sigma**2))
    )
    w_diag = w_coefs.reshape((n_points, 1))
    w_diag /= np.sum(w_diag)
    return w_diag


def pixel_dist_to_center(n_points, patch_width, center_id):
    """Extract the relative distance of each pixel to the patch center (in pixel space).

    Args:
        n_points: Total number of points in the patch.
        patch_width: Width of the square patch.
        center_id: ID of the patch center.

    Returns:
        Relative distance of each pixel to the patch center (in pixel space).
    """
    # Get coordinates (in pixel space) of all pixels in the patch
    point_idx = np.arange(n_points).reshape(patch_width, patch_width)
    x, y = np.meshgrid(np.arange(patch_width), np.arange(patch_width))
    pos = np.dstack((x, y))

    # Compute relative distance to patch center
    pos_center = pos[point_idx == center_id]
    return np.linalg.norm(pos - pos_center, axis=2)


def point_pair_features(pos_i, pos_j, normal_i, normal_j):
    """Return point pair features between two points.

    Args:
        pos_i: Location of point 1.
        pos_j: Location of point 2.
        normal_i: Surface normal of point 1.
        normal_j: Surface normal of point 2.

    Returns:
        Point pair features.
    """
    pseudo = pos_j - pos_i
    return torch.stack(
        [
            pseudo.norm(p=2),
            get_angle_torch(normal_i, pseudo),
            get_angle_torch(normal_j, pseudo),
            get_angle_torch(normal_i, normal_j),
        ]
    )


def scale_clip(to_scale, clip):
    """Clip values into a range and scale with the square root.

    This can be used to bring Gaussian and mean curvatures into a reasonable range
    and remove outliers, which makes it easier to handle noise.
    The sign is preserved before applying the square root.

    Args:
        to_scale: Array where each element should be scaled.
        clip: Range to which the array values should be clipped.

    Returns:
        Scaled values of the array.
    """
    to_scale = np.clip(to_scale, -clip, clip)
    negative = to_scale < 0
    scaled = np.sqrt(np.abs(to_scale))
    if len(scaled.shape) == 0:  # Just a scalar value
        if negative:
            scaled = scaled * -1
    else:  # An array
        scaled[negative] = scaled[negative] * -1
    return scaled


def log_sign(to_scale):
    """Apply symlog to the input array, preserving sign.

    This implementation ensures that the sign of the input values is preserved and
    avoids extreme outputs when values are close to 0.

    Args:
        to_scale: Array to scale.

    Returns:
        Scaled values of the array.
    """
    to_scale = np.asarray(to_scale)
    sign = np.sign(to_scale)  # Preserve sign
    abs_vals = np.abs(to_scale)
    log_vals = np.log(abs_vals + 1)  # Avoid extreme values around 0
    return sign * log_vals
