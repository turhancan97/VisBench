"""Datasets with a dense per-pixel target — v0.2.

The thing this module exists to get right is **geometry**. Everywhere else in
VisBench a dataset hands over a PIL image and the backbone's ``preprocess``
decides how to resize and crop it. That cannot work here: a depth map has to
survive exactly the same resize and crop as the image it belongs to, and the
dataset is the only place that holds both.

So a dense dataset applies the geometry itself and emits an image already at
the working resolution. The backbone's ``preprocess`` then resizes a square
image to the same square size — geometrically a no-op — and still applies its
own normalisation, which stays a backbone property.

This is the same resolution :class:`~visbench.data.pair_dataset.PairDataset`
reached for correspondence, and for the same reason: a homography expressed in
original pixels while features came from a 224 centre crop scored recall@1px at
0.003. A misaligned depth target fails less visibly — the numbers merely come
out bad — which is worse.
"""

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from visbench.data.base import BaseDataset, list_files
from visbench.utils.image import load_image

__all__ = [
    "DenseFolderDataset",
    "load_depth_map",
    "load_normal_map",
    "load_mask",
    "load_label_map",
    "load_edge_map",
]

#: Target file suffixes understood without a custom ``target_loader``.
_TARGET_SUFFIXES = (".npy", ".png", ".tiff", ".tif")


def load_depth_map(path: Path, scale: float = 1.0) -> torch.Tensor:
    """Read a depth map as a ``(H, W)`` float32 tensor in metres.

    ``.npy`` is taken at face value. A 16-bit PNG or TIFF is read as integers
    and divided by ``scale`` — the convention depth datasets use to store
    millimetres in an image container, and the reason ``scale`` has no default
    that could quietly be wrong for a new dataset: NYUv2 ships 1000, but
    nothing in the file says so.

    Invalid pixels stay 0, which is what every metric here treats as "no
    ground truth".
    """
    if path.suffix.lower() == ".npy":
        array = np.load(path)
    else:
        with Image.open(path) as handle:
            array = np.array(handle)

    if array.ndim != 2:
        raise ValueError(
            f"{path.name} holds a {array.ndim}D array {array.shape}; a depth map is 2D. "
            "Pass target_loader= for a layout this does not cover."
        )
    depth = torch.from_numpy(array.astype(np.float32))
    if scale != 1.0:
        depth = depth / scale
    return depth


def load_normal_map(path: Path) -> torch.Tensor:
    """Read a surface-normal map as a ``(3, H, W)`` float32 tensor.

    ``.npy`` is taken at face value, in whatever layout it is stored —
    ``(3, H, W)`` or ``(H, W, 3)``, disambiguated by which axis has length 3.
    An image file is read as 8-bit RGB and mapped ``2 * v / 255 - 1``, the
    encoding GeoNet and every other published NYU normal set uses.

    Vectors are L2-normalised, and any whose length is too small to have a
    meaningful direction becomes exactly ``(0, 0, 0)`` — the convention the
    metric and the loss both read as "no ground truth here", matching the role
    a zero plays in a depth map. That threshold is not fussy: in the 8-bit
    encoding an invalid pixel is stored as ``(128, 128, 128)``, decoding to a
    length of about 0.007, while a genuine unit normal decodes to within a
    percent of 1.
    """
    if path.suffix.lower() == ".npy":
        array = np.load(path).astype(np.float32)
        normals = torch.from_numpy(array)
    else:
        with Image.open(path) as handle:
            rgb = handle.convert("RGB")
            array = np.array(rgb).astype(np.float32)
        normals = torch.from_numpy(array) * (2.0 / 255.0) - 1.0

    if normals.ndim != 3:
        raise ValueError(
            f"{path.name} holds a {normals.ndim}D array {tuple(normals.shape)}; a normal map "
            "is 3D. Pass target_loader= for a layout this does not cover."
        )
    if normals.shape[0] != 3:
        if normals.shape[-1] != 3:
            raise ValueError(
                f"{path.name} has shape {tuple(normals.shape)}; expected a length-3 axis "
                "holding the x, y, z components."
            )
        normals = normals.permute(2, 0, 1)

    length = normals.norm(dim=0, keepdim=True)
    return torch.where(length > 0.1, normals / length.clamp(min=1e-8), torch.zeros_like(normals))


def load_mask(path: Path, ignore_index: int | None = None) -> torch.Tensor:
    """Read a binary segmentation mask as a ``(H, W)`` float32 tensor of 0 and 1.

    ``.npy`` is taken at face value; an image file is read as 8-bit greyscale,
    which covers both conventions in circulation — a mask stored as 0/1 and one
    stored as 0/255 — because the rule is simply **non-zero is foreground**. No
    normalisation and no scaling: a mask is a label, not a measurement, and
    dividing it by 255 would turn every foreground pixel into 1/255 and train
    the probe to predict background everywhere.

    For the same reason, do not pass ``max_target`` to
    :class:`DenseFolderDataset` for masks. It exists to mark out-of-range
    *sensor* readings invalid; against a label map it would silently erase the
    foreground class.

    Parameters
    ----------
    ignore_index:
        Raw value marking unlabelled pixels, matched against the **greyscale**
        value this function reads. Those pixels come back as ``-1``, which
        :func:`~visbench.metrics.dense.binary_iou` and the task's loss both read
        as "no ground truth here". Left ``None`` by default: for a plain
        foreground/background mask every pixel *is* labelled, and inventing an
        ignore region would quietly shrink what the probe is scored on. Bind it
        with ``functools.partial(load_mask, ignore_index=255)``.

    Warning
    -------
    **Not for palette (mode ``P``) files** — use :func:`load_label_map` and
    binarise its output. The ``convert("L")`` here resolves the palette, so a
    VOC ``SegmentationClass`` PNG arrives as greys, not indices: the void value
    255 becomes a light grey that is non-zero, i.e. *foreground*, and
    ``ignore_index=255`` never matches because it is comparing against the
    wrong number. Nothing raises; the masks are simply wrong at every object
    boundary.
    """
    if path.suffix.lower() == ".npy":
        array = np.load(path)
    else:
        with Image.open(path) as handle:
            array = np.array(handle.convert("L"))

    if array.ndim != 2:
        raise ValueError(
            f"{path.name} holds a {array.ndim}D array {array.shape}; a binary mask is 2D. "
            "Pass target_loader= for a layout this does not cover."
        )

    raw = torch.from_numpy(array)
    mask = (raw != 0).float()
    if ignore_index is not None:
        mask = torch.where(raw == ignore_index, torch.full_like(mask, -1.0), mask)
    return mask


def load_label_map(path: Path, ignore_index: int | None = 255) -> torch.Tensor:
    """Read a semantic label map as a ``(H, W)`` float32 tensor of class indices.

    The values are class *indices*, not intensities, so the file is read
    **without any mode conversion**. That is the whole difficulty here. VOC-style
    ``SegmentationClass`` PNGs are palette images (mode ``P``) whose raw bytes
    already are the class indices; ``convert("L")`` applies the palette and
    collapses it to greyscale, turning classes ``[0, 1, 15, 255]`` into
    ``[0, 38, 147, 220]``. That loads cleanly, trains, and scores — against
    labels that mean nothing. :func:`load_mask` converts to ``L`` precisely
    because a binary mask only cares whether a pixel is non-zero; a label map
    cares which number it is, so the two loaders cannot share that step.

    An ``RGB`` file is refused rather than guessed at: colour-coded maps exist,
    but recovering indices needs the dataset's palette, which this cannot know.

    Parameters
    ----------
    ignore_index:
        Raw value marking unlabelled pixels, returned as ``-1``. Defaults to
        **255**, the near-universal convention (VOC's object outlines, ADE20K,
        Cityscapes), because leaving it unmapped is not a neutral choice: 255
        would become a class index, and the probe would be trained and scored on
        a category that does not exist. This is the opposite default from
        :func:`load_mask`, where every pixel genuinely is labelled. Pass ``None``
        for a dataset that labels every pixel.

    Notes
    -----
    Ignored pixels are ``-1`` rather than 0 because **0 is a real class**
    (background) in every label map. Reusing the depth convention, where 0 means
    invalid, would discard every background pixel and train the probe to answer
    foreground everywhere.

    Do not pass ``max_target`` to :class:`DenseFolderDataset` for a label map,
    for the same reason it must not be passed for a mask: it marks values
    invalid, and against class indices it would erase whole categories.
    """
    if path.suffix.lower() == ".npy":
        array = np.load(path)
    else:
        with Image.open(path) as handle:
            if handle.mode == "RGB":
                raise ValueError(
                    f"{path.name} is an RGB image. A colour-coded label map needs its "
                    "dataset's palette to recover class indices, which cannot be guessed. "
                    "Pass target_loader= with a decoder for that palette."
                )
            # No convert(): for mode P this reads the palette *indices*, which is
            # exactly what a label map stores. See the docstring.
            array = np.array(handle)

    if array.ndim != 2:
        raise ValueError(
            f"{path.name} holds a {array.ndim}D array {array.shape}; a label map is 2D. "
            "Pass target_loader= for a layout this does not cover."
        )

    raw = torch.from_numpy(array.astype(np.int64))
    labels = raw.float()
    if ignore_index is not None:
        labels = torch.where(raw == ignore_index, torch.full_like(labels, -1.0), labels)
    return labels


def load_edge_map(path: Path, scale: float = 65535.0) -> torch.Tensor:
    """Read an edge-magnitude map as a ``(H, W)`` float32 tensor.

    ``.npy`` is taken at face value. An image file is read **without any mode
    conversion** and divided by ``scale``.

    Two things here are the opposite of :func:`load_depth_map`, and both are
    silent when got wrong.

    **The file is 16-bit, and converting it would quantise it.** Taskonomy's
    ``edge_texture`` maps are mode ``I;16``, whose raw values run to about
    10,500. ``convert("L")`` would rescale that into 0-255, throwing away six
    bits of edge magnitude; the probe would then train and score against a
    coarsened target with nothing raising. This is the same failure
    :func:`load_label_map` guards against for palette files, in a different
    container — the general rule being that a target's storage mode is part of
    its meaning, so the read must not normalise it away.

    **Zero is a real value: it means "no edge here".** Depth and normals treat
    0 and zero-length as "no ground truth", and a metric that reused that
    convention here would discard every flat, textureless region — which is
    most of most frames — and score the probe only where it already knows an
    edge exists. Edge magnitude is a *measurement everywhere*, so there is no
    validity mask and nothing is excluded. For the same reason, **do not pass
    ``max_target``** to :class:`DenseFolderDataset` for an edge map: it marks
    values invalid, and against this target it would delete exactly the
    strongest edges.

    Parameters
    ----------
    scale:
        Divisor applied to integer files. Defaults to **65535**, the full range
        of the uint16 container, which is the meaningful choice for a bare call:
        it says "normalise this container" and nothing about any one dataset.

        :class:`~visbench.data.taskonomy.TaskonomyDataset` deliberately passes
        **1000** instead, and its docstring carries the measurement. In short:
        real maps reach only about 0.16 of the container, so at 65535 a frame's
        mean edge magnitude is 0.011 — and the probe's L1 loss has a sign-valued
        gradient whose step size does not shrink to match, so it oscillates
        rather than converging. Ignored for ``.npy``.
    """
    if path.suffix.lower() == ".npy":
        array = np.load(path)
    else:
        with Image.open(path) as handle:
            if handle.mode == "RGB":
                raise ValueError(
                    f"{path.name} is an RGB image; an edge-magnitude map is single-channel. "
                    "Pass target_loader= for a layout this does not cover."
                )
            # No convert(): mode I;16 reads straight to uint16 here, which is
            # the magnitude the file stores. See the docstring.
            array = np.array(handle)

    if array.ndim != 2:
        raise ValueError(
            f"{path.name} holds a {array.ndim}D array {array.shape}; an edge map is 2D. "
            "Pass target_loader= for a layout this does not cover."
        )

    edges = torch.from_numpy(array.astype(np.float32))
    if scale != 1.0:
        edges = edges / scale
    return edges


#: How a dense target is resampled to the working geometry (#173).
#:
#: ``"pil_nearest"`` (the default since #173) resamples with PIL's
#: nearest-neighbour, which shares PIL's centre-aligned pixel geometry with the
#: bicubic resize the *image* goes through, so a target lands exactly on its
#: image. ``"torch_nearest"`` is ``torch.nn.functional.interpolate(mode=
#: "nearest")``, which is left-aligned: every dense number published before
#: #173 was produced with it, and a target sat a sub-pixel from its image (1.7%
#: of a VOC map's pixels moved, always at boundaries). Kept so those cells can be
#: reproduced. torch's own ``"nearest-exact"`` was measured and rejected: it
#: still differs from PIL on 20% of pixels for Taskonomy's 512 -> 224 resize.
TARGET_RESAMPLES = ("pil_nearest", "torch_nearest")
DEFAULT_TARGET_RESAMPLE = "pil_nearest"
#: The pre-#173 behaviour. Records produced with it carry no ``target_resample``
#: key, so it alone is left out of fingerprints and ``describe()``.
LEGACY_TARGET_RESAMPLE = "torch_nearest"


def check_target_resample(method: str) -> str:
    if method not in TARGET_RESAMPLES:
        raise ValueError(f"target_resample must be one of {TARGET_RESAMPLES}, got {method!r}")
    return method


def resample_target(
    channelled: torch.Tensor, size: tuple[int, int], method: str = DEFAULT_TARGET_RESAMPLE
) -> torch.Tensor:
    """Resize a ``(C, H, W)`` target to ``size = (height, width)``, nearest-neighbour.

    Nearest-neighbour by design, for every method: interpolating a target
    invents values across discontinuities. ``method`` chooses whose pixel
    geometry it follows; see :data:`TARGET_RESAMPLES`. The PIL path goes through
    float32 ``"F"`` images one channel at a time, which keeps ``NaN`` holes and
    every integer label below 2**24 exactly.
    """
    check_target_resample(method)
    height, width = size
    if method == "torch_nearest":
        # Exactly the pre-#173 call, so a legacy run reproduces bit for bit.
        return torch.nn.functional.interpolate(
            channelled[None], size=(height, width), mode="nearest"
        )[0]
    planes = []
    for plane in channelled:
        array = plane.detach().cpu().numpy().astype(np.float32, copy=False)
        resized = Image.fromarray(array).resize((width, height), Image.Resampling.NEAREST)
        planes.append(torch.from_numpy(np.array(resized, dtype=np.float32)))
    return torch.stack(planes).to(channelled.dtype)


class DenseFolderDataset(BaseDataset):
    """Images and their per-pixel targets, in two parallel folders.

    ::

        root/
          images/  scene_0001.jpg ...
          depths/  scene_0001.npy ...

    Pairing is by **stem**, not by position: two sorted listings can silently
    drift apart when one folder gains a file, and a depth map paired with the
    wrong image produces a plausible bad number rather than an error. A stem
    present in one folder and not the other raises.
    """

    #: All three are in dataset order and :meth:`BaseDataset.subset` reindexes
    #: them together. Slicing one alone would pair a target with the wrong
    #: image — silently, since every later step would still see equal lengths.
    #: Annotated rather than inferred, so a subclass may add to it —
    #: TaskonomyDataset appends ``mask_paths``, and a narrowed 3-tuple type
    #: would make that an error.
    _parallel_attrs: tuple[str, ...] = ("stems", "image_paths", "target_paths")

    def __init__(
        self,
        root: str | Path,
        image_dir: str = "images",
        target_dir: str = "depths",
        split: str = "train",
        image_size: int = 224,
        target_scale: float = 1.0,
        max_target: float | None = None,
        target_loader: Callable[[Path], torch.Tensor] | None = None,
        extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp"),
        stems: Sequence[str] | None = None,
        target_resample: str = DEFAULT_TARGET_RESAMPLE,
    ) -> None:
        """Index the folder pair.

        Parameters
        ----------
        image_size:
            Working resolution. Both image and target are resized on their short
            side and centre-cropped to this, together. Must suit the backbone:
            a ViT needs a multiple of its patch size.
        target_scale:
            Divisor applied to integer target files — 1000 for a dataset storing
            millimetres in a 16-bit PNG. Ignored for ``.npy``.
        max_target:
            Values above this are set to 0, i.e. marked invalid. Depth sensors
            report garbage beyond their range; probe3d applies the same cap at
            10 m for NYUv2, inside its loss. Applying it once here means the
            training loss and the reported metric mask identically, which they
            must, or the probe is optimised against pixels it is not scored on.
        stems:
            Restrict the dataset to these stems, in this order — how a real
            benchmark's official split is expressed. VOC ships 17k images beside
            2.9k segmentation labels and names the train/val members in
            ``ImageSets/Segmentation/*.txt``; without this the folders look like
            a catastrophic mismatch and pairing rightly refuses. A stem missing
            from either folder raises, so a truncated split file cannot quietly
            shrink the run. Left ``None``, every stem must appear in both.
        target_resample:
            How the target follows the image's resize; see
            :data:`TARGET_RESAMPLES`. ``"torch_nearest"`` reproduces every dense
            cell published before #173.
        """
        self._init_geometry(
            root=root,
            split=split,
            image_size=image_size,
            target_scale=target_scale,
            max_target=max_target,
            target_loader=target_loader,
            target_resample=target_resample,
        )
        self.extensions = tuple(ext.lower() for ext in extensions)

        image_root = self.root / image_dir
        target_root = self.root / target_dir
        for label, directory in (("image_dir", image_root), ("target_dir", target_root)):
            if not directory.is_dir():
                raise NotADirectoryError(
                    f"{label}={directory.name!r} is not a directory under {self.root}"
                )

        images = {path.stem: path for path in list_files(image_root, self.extensions)}
        targets = {path.stem: path for path in list_files(target_root, _TARGET_SUFFIXES)}
        if not images:
            raise ValueError(f"No images with extensions {self.extensions} under {image_root}")

        if stems is None:
            unmatched = sorted(set(images) ^ set(targets))
            if unmatched:
                shown = ", ".join(unmatched[:5])
                more = f" (and {len(unmatched) - 5} more)" if len(unmatched) > 5 else ""
                raise ValueError(
                    f"{len(unmatched)} file stem(s) appear in only one of {image_dir}/ and "
                    f"{target_dir}/: {shown}{more}. Pairing is by stem, so a partial overlap "
                    "would silently drop or mismatch data. Pass stems= to use an official "
                    "split list instead."
                )
            selected = sorted(images)
        else:
            selected = list(stems)
            if not selected:
                raise ValueError("stems= is empty; nothing to load")
            missing = [stem for stem in selected if stem not in images or stem not in targets]
            if missing:
                shown = ", ".join(missing[:5])
                more = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
                raise ValueError(
                    f"{len(missing)} stem(s) from stems= are absent from {image_dir}/ or "
                    f"{target_dir}/: {shown}{more}. A split naming files that are not there "
                    "would silently evaluate on fewer images than it claims."
                )

        self.stems = selected
        self.image_paths = [images[stem] for stem in self.stems]
        self.target_paths = [targets[stem] for stem in self.stems]

    def _init_geometry(
        self,
        root: str | Path,
        split: str,
        image_size: int,
        target_scale: float,
        max_target: float | None,
        target_loader: Callable[[Path], torch.Tensor] | None,
        target_resample: str = DEFAULT_TARGET_RESAMPLE,
    ) -> None:
        """Validate and store everything :meth:`target` and :meth:`_crop_image` read.

        Split out of ``__init__`` so that a subclass indexing a *different*
        folder layout — :class:`~visbench.data.taskonomy.TaskonomyDataset`, whose
        files are nested per building and whose two domains do not share a
        filename — reuses this geometry rather than reimplementing it.

        That reuse is the point. Step 6c-1 kept
        :class:`~visbench.data.detection.DetectionFolderDataset`'s crop
        byte-identical to this one and asserted it in a test, because a target
        and its image drifting apart is silent. Sharing the code is the stronger
        version of the same guarantee: there is no second copy to drift.
        """
        self.root = Path(root)
        if not self.root.is_dir():
            raise NotADirectoryError(f"Dataset root does not exist: {self.root}")
        if image_size < 1:
            raise ValueError(f"image_size must be >= 1, got {image_size}")
        if max_target is not None and max_target <= 0:
            raise ValueError(f"max_target must be positive, got {max_target}")

        self.name = self.root.name
        self.split = split
        self.image_size = image_size
        self.target_scale = target_scale
        self.max_target = max_target
        self._target_loader = target_loader
        self.target_resample = check_target_resample(target_resample)

    # -- reading -------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, index: int) -> tuple[Any, torch.Tensor]:
        """Return ``(pil_image, target)``, both already at the working geometry."""
        image = self._crop_image(load_image(self.image_paths[index]))
        return image, self.target(index)

    def _crop_image(self, image: Image.Image) -> Image.Image:
        """Resize the short side to ``image_size``, then centre-crop."""
        width, height = image.size
        scale = self.image_size / min(width, height)
        resized = image.resize(
            (
                max(self.image_size, round(width * scale)),
                max(self.image_size, round(height * scale)),
            ),
            Image.Resampling.BICUBIC,
        )
        return self._centre_crop(resized)

    def _centre_crop(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        left = (width - self.image_size) // 2
        top = (height - self.image_size) // 2
        return image.crop((left, top, left + self.image_size, top + self.image_size))

    def _load_raw_target(self, index: int) -> torch.Tensor:
        """The target as stored, before any geometry — ``(H, W)`` or ``(C, H, W)``.

        Split out of :meth:`target` so a subclass can consult a *second* file for
        the same item, which ``target_loader`` cannot express: it is one callable
        taking one path, and there is nowhere to pass a companion.
        :class:`~visbench.data.taskonomy.TaskonomyDataset` needs exactly that for
        the domains whose invalid regions live in ``mask_valid/`` rather than in
        the target's own values.

        Overriding **this** rather than :meth:`target` is the point: everything
        after — the shape check, the resize, the centre crop, the
        nearest-neighbour resampling and ``max_target`` — stays shared, so a
        masked target cannot pick up a different geometry from an unmasked one.
        That is the same reasoning that put :meth:`_init_geometry` here.

        Masking belongs *before* the resize, and is done there by every caller.
        The invalid marker survives nearest-neighbour resampling unchanged (a 0
        stays 0, a ``NaN`` stays ``NaN``), whereas masking afterwards would need
        the mask resized in lockstep — a second geometry to keep in agreement,
        which is the failure this class exists to avoid.
        """
        path = self.target_paths[index]
        if self._target_loader is not None:
            return self._target_loader(path)
        return load_depth_map(path, scale=self.target_scale)

    def target(self, index: int) -> torch.Tensor:
        """The target for item ``index``, at the working resolution.

        Shape follows the loader: ``(image_size, image_size)`` for a scalar map
        such as depth, ``(C, image_size, image_size)`` for a vector one such as
        surface normals.

        Resampled **nearest-neighbour**, never bilinear. Interpolating a depth
        map averages across depth discontinuities, inventing surfaces at object
        boundaries that no sensor saw; worse, it averages valid pixels with the
        zeros marking holes, turning a sharp invalid region into a halo of
        plausible-looking wrong depths that the valid mask no longer excludes.
        A normal map has the same problem twice over — averaging two unit
        vectors across an edge gives a direction that is not merely wrong but
        not even unit length.
        """
        path = self.target_paths[index]
        target = self._load_raw_target(index)

        if target.ndim not in (2, 3):
            raise ValueError(
                f"target_loader returned {target.ndim}D for {path.name}; expected (H, W) "
                "for a scalar map or (C, H, W) for a vector one"
            )
        scalar = target.ndim == 2
        channelled = target[None] if scalar else target

        height, width = channelled.shape[-2:]
        scale = self.image_size / min(height, width)
        resized = resample_target(
            channelled,
            (
                max(self.image_size, round(height * scale)),
                max(self.image_size, round(width * scale)),
            ),
            self.target_resample,
        )

        top = (resized.shape[-2] - self.image_size) // 2
        left = (resized.shape[-1] - self.image_size) // 2
        cropped = resized[..., top : top + self.image_size, left : left + self.image_size]

        if self.max_target is not None:
            if not scalar:
                raise ValueError(
                    f"max_target={self.max_target} caps a scalar quantity, but "
                    f"{path.name} holds a {cropped.shape[0]}-channel map. Mark invalid "
                    "pixels inside target_loader instead, where the convention for this "
                    "target type is known."
                )
            # Marked invalid, not clamped: a pixel beyond the sensor's range is
            # unknown, and clamping it to the cap would train and score against
            # a wall of fabricated depth at exactly max_target.
            cropped = torch.where(cropped > self.max_target, torch.zeros_like(cropped), cropped)
        return cropped[0] if scalar else cropped

    def targets(self) -> torch.Tensor:
        """Every target stacked, ``(N, ...)`` over :meth:`target`'s shape.

        Reads every target file. That is unavoidable — a dense task is scored
        per pixel — but it is why this is a separate call from
        :meth:`cache_identity`, which resolves cached *images* without touching
        anything.
        """
        return torch.stack([self.target(index) for index in range(len(self))])

    def labels(self) -> list:
        """Targets in index order, satisfying the :class:`BaseDataset` contract."""
        return [self.target(index) for index in range(len(self))]

    # -- identity ------------------------------------------------------------

    def cache_identity(self, index: int) -> str:
        """Token for the cropped *image* only.

        Deliberately excludes the target: cached features depend on the image
        and nothing else, so editing a depth map must not invalidate an
        extraction that is still perfectly valid. Includes ``image_size``
        because :meth:`__getitem__` resizes and centre-crops to it, so the same
        file read raw (by :class:`~visbench.data.image_folder.ImageFolderDataset`)
        or at another resolution produces different pixels and must not share an
        identity memo entry. The target does appear in :meth:`fingerprint`,
        where the question is which data produced a score.
        """
        path = self.image_paths[index]
        stat = path.stat()
        return f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|crop={self.image_size}"

    def fingerprint(self) -> str:
        """Short hash over both file lists, plus the geometry that shaped them.

        ``image_size`` is folded in because it is not a presentation detail
        here: it decides the crop, so the same folder at two resolutions is two
        different sets of targets and the records must not collide.
        """
        digest = hashlib.sha256()
        digest.update(
            f"{self.name}|{self.split}|{len(self.stems)}|{self.image_size}|"
            f"{self.target_scale}|{self.max_target}".encode()
        )
        # Only when not the legacy method, so a pre-#173 cell re-run with
        # target_resample="torch_nearest" reproduces its published fingerprint,
        # and an aligned run can never share a board with it.
        if self.target_resample != LEGACY_TARGET_RESAMPLE:
            digest.update(f"|resample={self.target_resample}".encode())
        # strict=True: images and targets are paired by index everywhere in this
        # class, so unequal lengths mean the pairing is already wrong. Truncating
        # here would fold a *shorter* list into a fingerprint that still looks
        # valid, and the split would train happily on misaligned supervision.
        for image_path, target_path in zip(self.image_paths, self.target_paths, strict=True):
            digest.update(
                f"{image_path.name}|{image_path.stat().st_size}|"
                f"{target_path.name}|{target_path.stat().st_size}".encode()
            )
        return digest.hexdigest()[:16]

    def describe(self) -> dict:
        info = super().describe()
        info["image_size"] = self.image_size
        if self.target_resample != LEGACY_TARGET_RESAMPLE:
            info["target_resample"] = self.target_resample
        return info
