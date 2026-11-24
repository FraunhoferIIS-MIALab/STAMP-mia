from __future__ import annotations

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import logging
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import List, Literal, Tuple, cast

import h5py
import matplotlib.pyplot as plt
import numpy as np
import openslide
import torch
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from packaging.version import Version
from PIL import Image
from torch import Tensor
from torch.func import jacrev

from stamp.modeling.config import TrainConfig
from stamp.modeling.data import (
    get_coords,
    get_stride,
    patient_to_ground_truth_from_clini_table_,
    slide_to_patient_from_slide_table_,
)
from stamp.modeling.deploy import load_model_from_ckpt
from stamp.preprocessing import supported_extensions
from stamp.preprocessing.tiling import get_slide_mpp_
from stamp.types import DeviceLikeType, FeaturePath, Microns, SlideMPP, TilePixels

_logger = logging.getLogger("stamp")

_SlideLike = openslide.OpenSlide | openslide.ImageSlide

_HEATMAP_CMAPS = {
    "classification": "RdBu_r",
    "regression": "magma",
    "survival": "Reds",
}


def _gradcam_per_category(
    model: torch.nn.Module,
    feats: Tensor,
    coords: Tensor,
) -> Tensor:
    feat_dim = -1

    jac = cast(
        Tensor,
        jacrev(
            lambda bags: model.forward(
                bags.unsqueeze(0),
                coords=coords.unsqueeze(0),
                mask=None,
            ).squeeze(0)
        )(feats),
    )

    cam = (feats * jac).mean(feat_dim).abs()
    cam = torch.softmax(cam, dim=-1)
    return cam.permute(-1, -2)


def _attention_rollout_single(
    model: torch.nn.Module,
    feats: Tensor,
    coords: Tensor,
) -> Tensor:
    """Return ViT CLS-to-tile relevance accumulated across attention layers."""
    forward_with_attention = getattr(model, "forward_with_attention", None)
    if forward_with_attention is None:
        raise ValueError("Attention rollout is supported for standard ViT models only.")

    with torch.no_grad():
        _, attention_maps = forward_with_attention(
            feats.unsqueeze(0),
            coords=coords.unsqueeze(0),
            mask=None,
        )

    if not attention_maps:
        raise RuntimeError("No attention maps collected from transformer layers.")

    rollout = torch.eye(
        attention_maps[0].shape[-1],
        dtype=attention_maps[0].dtype,
        device=attention_maps[0].device,
    )
    for attention in attention_maps:
        attention = attention[0].mean(dim=0)
        attention = attention + torch.eye(
            attention.shape[-1], dtype=attention.dtype, device=attention.device
        )
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        rollout = rollout @ attention

    return rollout[0, 1:]


def _gradcam_single(
    model: torch.nn.Module,
    feats: Tensor,
    coords: Tensor,
) -> Tensor:
    """
    Grad-CAM-like relevance for regression/survival models using Jacobian-based
    mechanism (same math as classification but single-output case).
    """
    feat_dim = -1

    jac = cast(
        Tensor,
        jacrev(
            lambda bags: model.forward(
                bags.unsqueeze(0),
                coords=coords.unsqueeze(0),
                mask=None,
            ).squeeze()
        )(feats),
    )

    cam = (feats * jac).mean(feat_dim).abs()  # [tile]

    return cam


def _single_tile_relevance(
    model: torch.nn.Module,
    feats: Tensor,
    coords: Tensor,
    *,
    relevance_method: Literal["gradcam", "attention_rollout"],
    model_name: str | None,
) -> Tensor:
    if relevance_method == "gradcam":
        return _gradcam_single(model=model, feats=feats, coords=coords)
    if model_name != "vit":
        raise ValueError(
            "Attention rollout heatmaps are supported for standard ViT models only."
        )
    return _attention_rollout_single(model=model, feats=feats, coords=coords)


def _normalize_sequential_scores(scores: Tensor) -> Tensor:
    """Map tile relevance to a robust [0, 1] range for colormap rendering."""
    finite_scores = scores[torch.isfinite(scores)]
    if finite_scores.numel() == 0:
        return torch.zeros_like(scores)

    low, high = torch.quantile(
        finite_scores, torch.tensor([0.02, 0.98], device=scores.device)
    )
    scale = high - low
    if scale <= torch.finfo(scores.dtype).eps:
        return torch.zeros_like(scores)

    return ((scores - low) / scale).clamp(0, 1)


def _normalize_signed_scores(scores: Tensor) -> Tensor:
    """Map signed tile evidence to a robust [-1, 1] range for diverging maps."""
    finite_scores = scores[torch.isfinite(scores)]
    if finite_scores.numel() == 0:
        return torch.zeros_like(scores)

    scale = torch.quantile(finite_scores.abs(), 0.98)
    if scale <= torch.finfo(scores.dtype).eps:
        return torch.zeros_like(scores)

    return (scores / scale).clamp(-1, 1)


def _vals_to_im(
    scores: Tensor,
    coords_norm: Tensor,
) -> Tensor:
    """Arranges scores in a 2d grid according to coordinates"""
    size = coords_norm.max(0).values.flip(0) + 1
    im = torch.zeros((*size.tolist(), *scores.shape[1:])).type_as(scores)

    flattened_im = im.flatten(end_dim=1)
    flattened_coords = coords_norm[:, 1] * im.shape[1] + coords_norm[:, 0]
    flattened_im[flattened_coords] = scores

    im = flattened_im.reshape_as(im)

    return im


def _get_thumbnail(
    slide: _SlideLike,
    *,
    attention: torch.Tensor,
    default_slide_mpp: SlideMPP | None,
    cell_size_um: Microns,
) -> np.ndarray:
    mpp = get_slide_mpp_(slide, default_mpp=default_slide_mpp)
    dims_um = np.array(slide.dimensions) * mpp
    thumb_size = tuple(
        np.round(dims_um * 8 / float(cell_size_um)).astype(int).tolist()
    )
    thumb = np.array(
        slide.get_thumbnail(thumb_size)
    )
    return thumb[: attention.shape[0] * 8, : attention.shape[1] * 8]


def _show_thumb(
    slide: _SlideLike,
    thumb_ax: Axes,
    attention: Tensor,
    default_slide_mpp: SlideMPP | None,
    cell_size_um: Microns,
) -> np.ndarray:
    thumb = _get_thumbnail(
        slide,
        attention=attention,
        default_slide_mpp=default_slide_mpp,
        cell_size_um=cell_size_um,
    )
    thumb_ax.imshow(thumb)
    return thumb


def _get_thumb_array(
    slide,
    attention: torch.Tensor,
    default_slide_mpp: SlideMPP | None,
    cell_size_um: Microns,
) -> np.ndarray:
    """
    Return a cropped thumbnail as a NumPy array without plotting.
    Use this instead of _show_thumb() when no Axes object is available.
    """
    return _get_thumbnail(
        slide,
        attention=attention,
        default_slide_mpp=default_slide_mpp,
        cell_size_um=cell_size_um,
    )


def _export_ranked_tiles(
    *,
    slide: _SlideLike,
    tiles_dir: Path,
    stem: str,
    label: str,
    tile_scores: Tensor,
    coords_tile_slide_px: Tensor,
    tile_size_slide_px: TilePixels,
    topk: int,
    bottomk: int,
) -> None:
    """Save the highest- and lowest-scoring tiles for a slide."""
    scores = tile_scores.detach().flatten().cpu()
    if scores.numel() == 0:
        return

    def _save_tile(*, prefix: str, rank: int, tile_index: int, score: float) -> None:
        slide.read_region(
            tuple(coords_tile_slide_px[tile_index].tolist()),
            0,
            (tile_size_slide_px, tile_size_slide_px),
        ).convert("RGB").save(
            tiles_dir / f"{prefix}_{rank:02d}-{stem}-{label}={score:0.2f}.jpg"
        )

    top_count = min(topk, scores.numel())
    if top_count > 0:
        top_scores, top_indices = scores.topk(top_count)
        for rank, (score, index) in enumerate(zip(top_scores, top_indices), start=1):
            _save_tile(
                prefix="top",
                rank=rank,
                tile_index=int(index.item()),
                score=float(score.item()),
            )

    bottom_count = min(bottomk, scores.numel())
    if bottom_count > 0:
        bottom_scores, bottom_indices = (-scores).topk(bottom_count)
        for rank, (score, index) in enumerate(
            zip(bottom_scores, bottom_indices), start=1
        ):
            _save_tile(
                prefix="bottom",
                rank=rank,
                tile_index=int(index.item()),
                score=float((-score).item()),
            )


def _show_class_map(
    class_ax: Axes,
    top_score_indices: Tensor,
    gradcam_2d: Tensor,
    categories: Collection[str],
) -> Tuple[np.ndarray, List[Patch]]:
    """Returns the class map image and legend patches for saving separately"""
    cmap = plt.get_cmap("Pastel1")
    classes = cast(np.ndarray, cmap(top_score_indices.cpu().numpy()))
    classes[..., -1] = (gradcam_2d.sum(-1) > 0).detach().cpu().numpy() * 1.0
    class_ax.imshow(classes)

    legend_patches = [
        Patch(facecolor=cmap(i), label=cat) for i, cat in enumerate(categories)
    ]
    class_ax.legend(handles=legend_patches)

    return classes, legend_patches


def _create_overlay(
    thumb: np.ndarray,
    score_im: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Creates an overlay of the heatmap over the thumbnail."""
    # Resize score_im to match thumbnail size
    thumb_height, thumb_width = thumb.shape[:2]
    score_resized = Image.fromarray(np.uint8(score_im * 255)).resize(
        (thumb_width, thumb_height), resample=Image.Resampling.NEAREST
    )
    score_resized = np.array(score_resized) / 255.0

    # Convert thumbnail to float for blending
    thumb_float = thumb.astype(float) / 255.0

    # Create overlay where heatmap alpha channel > 0
    mask = score_resized[..., -1] > 0
    overlay = thumb_float.copy()

    # Blend heatmap with thumbnail where mask is True
    overlay[mask] = alpha * score_resized[mask, :3] + (1 - alpha) * thumb_float[mask]

    return (overlay * 255).astype(np.uint8)


def _add_heatmap_colorbar(
    fig: Figure,
    ax: Axes,
    task: Literal["classification", "regression", "survival"],
) -> None:
    signed = task == "classification"
    # Images are already RGBA, so their imshow artist has no scalar color mapping.
    mappable = ScalarMappable(
        norm=Normalize(vmin=-1 if signed else 0, vmax=1),
        cmap=_HEATMAP_CMAPS[task],
    )
    fig.colorbar(
        mappable,
        ax=ax,
        orientation="horizontal",
        fraction=0.08,
        pad=0.08,
        ticks=[-1, -0.5, 0, 0.5, 1] if signed else [0, 0.25, 0.5, 0.75, 1],
        label=(
            "Normalized class evidence (per slide and class)"
            if signed
            else "Normalized relevance (per slide)"
        ),
    )


def _create_plotted_overlay(
    thumb: np.ndarray,
    score_im: np.ndarray,
    category: str,
    slide_score: float,
    alpha: float,
    *,
    task: Literal["classification", "regression", "survival"],
) -> Tuple[Figure, Axes]:
    """Creates a plotted overlay with title, legend, and normalized color scale."""
    overlay = _create_overlay(thumb, score_im, alpha)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(overlay)
    ax.set_title(f"{category} - Slide Score: {slide_score:.3f}", fontsize=16, pad=20)
    ax.axis("off")

    if task == "classification":
        legend_elements = [
            Patch(facecolor="red", alpha=0.7, label="Positive"),
            Patch(facecolor="blue", alpha=0.7, label="Negative"),
        ]
        ax.legend(
            handles=legend_elements, loc="upper right", bbox_to_anchor=(0.98, 0.98)
        )

    _add_heatmap_colorbar(fig, ax, task)
    fig.tight_layout()
    return fig, ax


def _caption_ground_truth(
    h5_path: Path, training_config: TrainConfig | None
) -> str | None:
    if training_config is None:
        _logger.warning(
            "Skipping combined classification figure for %s: the training configuration "
            "is required to read caption GT from training.clini_table.",
            h5_path.name,
        )
        return None

    _logger.warning(
        "Heatmap captions use the clinical table from TRAINING: %s "
        "(GT column: %s; slide table: %s). Ensure it contains the correct GT "
        "for the slides being visualized.",
        training_config.clini_table,
        training_config.ground_truth_label,
        training_config.slide_table,
    )
    if training_config.slide_table is None or not isinstance(
        training_config.ground_truth_label, str
    ):
        raise ValueError(
            "Combined classification captions require training.slide_table and a "
            "single training.ground_truth_label."
        )
    patient_to_gt = patient_to_ground_truth_from_clini_table_(
        clini_table_path=training_config.clini_table,
        patient_label=training_config.patient_label,
        ground_truth_label=training_config.ground_truth_label,
    )
    slide_to_patient = slide_to_patient_from_slide_table_(
        slide_table_path=training_config.slide_table,
        feature_dir=h5_path.parent,
        patient_label=training_config.patient_label,
        filename_label=training_config.filename_label,
    )
    patient = slide_to_patient.get(FeaturePath(h5_path))
    ground_truth = patient_to_gt.get(patient) if patient is not None else None
    if not isinstance(ground_truth, str) or ground_truth.strip().casefold() not in {
        "methylated",
        "unmethylated",
    }:
        _logger.warning(
            "Skipping combined methylation figure for %s: no valid Methylated/"
            "Unmethylated GT in the training tables (patient=%s, GT=%r).",
            h5_path.name,
            patient,
            ground_truth,
        )
        return None
    return ground_truth.strip().capitalize()


def _create_methylation_figure(
    *,
    thumb: np.ndarray,
    score_im: np.ndarray,
    ground_truth: str,
    predicted: str,
    predicted_score: float,
    opacity: float,
) -> Figure:
    fig = plt.figure(figsize=(14, 6), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.04])
    original_ax = fig.add_subplot(grid[0, 0])
    overlay_ax = fig.add_subplot(grid[0, 1])
    colorbar_ax = fig.add_subplot(grid[0, 2])
    original_ax.imshow(thumb)
    original_ax.set_title("Original image")
    overlay_ax.imshow(_create_overlay(thumb, score_im, opacity))
    overlay_ax.set_title("Attention Map Overlay")
    for ax in (original_ax, overlay_ax):
        ax.axis("off")
    colorbar = fig.colorbar(
        ScalarMappable(
            norm=Normalize(vmin=-1, vmax=1),
            cmap=_HEATMAP_CMAPS["classification"],
        ),
        cax=colorbar_ax,
        orientation="vertical",
        ticks=[-1, -0.5, 0, 0.5, 1],
        label="Normalized evidence (per slide)",
    )
    colorbar.set_ticklabels(
        ["-1 (Unmethylated)", "-0.5", "0 (Neutral)", "0.5", "1 (Methylated)"]
    )
    fig.suptitle(
        f"GT = {ground_truth} | Predicted = {predicted} "
        f"(Score = {predicted_score:.3f})",
        fontsize=16,
    )
    return fig


def _generate_heatmaps_for_slide(
    *,
    wsi_path: Path,
    h5_path: Path,
    checkpoint_path: Path,
    plots_dir: Path,
    raw_dir: Path,
    tiles_dir: Path,
    device: DeviceLikeType,
    default_slide_mpp: SlideMPP | None,
    opacity: float,
    topk: int,
    bottomk: int,
    relevance_method: Literal["gradcam", "attention_rollout"] = "gradcam",
    training_config: TrainConfig | None = None,
) -> None:
    slide = openslide.open_slide(wsi_path)
    try:
        slide_mpp = get_slide_mpp_(slide, default_mpp=default_slide_mpp)
        assert slide_mpp is not None, "could not determine slide MPP"

        with h5py.File(h5_path) as h5:
            feat_type = h5.attrs.get("feat_type", None)
            if feat_type is not None and feat_type != "tile":
                raise ValueError(
                    f"Feature file {h5_path} is a slide or patient level feature. Heatmaps are currently supported for tile-level features only."
                )
            feats_np = np.asarray(h5["feats"])
            feats = torch.from_numpy(feats_np).float().to(device)
            coords_info = get_coords(h5)
            coords_um = torch.from_numpy(coords_info.coords_um).float()
            try:
                stride_um = Microns(get_stride(coords_um))
            except ValueError:
                stride_um = coords_info.tile_size_um
                _logger.warning(
                    "could not infer tile stride for %s; falling back to tile_size_um=%s",
                    h5_path.name,
                    stride_um,
                )

            tile_size_slide_px = TilePixels(
                int(round(float(coords_info.tile_size_um) / slide_mpp))
            )

        # grid coordinates, i.e. the top-left most tile is (0, 0), the one to its right (0, 1) etc.
        coords_norm = (coords_um / stride_um).round().long()

        # coordinates as used by OpenSlide
        coords_tile_slide_px = torch.round(coords_um / slide_mpp).long()

        model = load_model_from_ckpt(checkpoint_path).eval()

        # TODO: Update version when a newer model logic breaks heatmaps.
        stamp_version = str(getattr(model, "stamp_version", ""))
        if Version(stamp_version) < Version("2.5.0"):
            raise ValueError(
                f"model has been built with stamp version {stamp_version} "
                f"which is incompatible with the current version."
            )

        # Score for the entire slide
        slide_score = (
            model.model(
                feats.unsqueeze(0),
                coords=coords_um.unsqueeze(0),
                mask=None,
            ).squeeze(0)
            # .softmax(0)
        )

        match model.hparams["task"]:
            case "classification":
                slide_score = slide_score.softmax(0)
                # Find the class with highest probability
                highest_prob_class_idx = int(slide_score.argmax().item())
                category_names = [str(cat).strip().casefold() for cat in model.categories]
                methylated_idx = (
                    category_names.index("methylated")
                    if len(category_names) == 2
                    and set(category_names) == {"methylated", "unmethylated"}
                    else None
                )
                caption_gt = (
                    _caption_ground_truth(h5_path, training_config)
                    if methylated_idx is not None
                    else None
                )

                gradcam = _gradcam_per_category(
                    model=model.model,
                    feats=feats,
                    coords=coords_um,
                )  # shape: [tile, category]
                gradcam_2d = _vals_to_im(
                    gradcam,
                    coords_norm,
                ).detach()  # shape: [width, height, category]

                with torch.no_grad():
                    scores = torch.softmax(
                        model.model(
                            feats.unsqueeze(-2),
                            coords=coords_um.unsqueeze(-2),
                            mask=torch.zeros(
                                len(feats), 1, dtype=torch.bool, device=device
                            ),
                        ),
                        dim=1,
                    )  # shape: [tile, category]
                scores_2d = _vals_to_im(
                    scores, coords_norm
                ).detach()  # shape: [width, height, category]

                fig, axs = plt.subplots(
                    nrows=2, ncols=max(2, len(model.categories)), figsize=(12, 8)
                )

                # Generate class map and save it separately
                classes_img, legend_patches = _show_class_map(
                    class_ax=axs[0, 1],
                    top_score_indices=scores_2d.topk(2).indices[:, :, 0],
                    gradcam_2d=gradcam_2d,
                    categories=model.categories,
                )

                # Save class map to raw folder
                target_size = np.array(classes_img.shape[:2][::-1]) * 8
                Image.fromarray(np.uint8(classes_img * 255)).resize(
                    tuple(target_size), resample=Image.Resampling.NEAREST
                ).save(raw_dir / f"{h5_path.stem}-classmap.png")

                # Generate overview thumbnail first (moved up)
                thumb = _show_thumb(
                    slide=slide,
                    thumb_ax=axs[0, 0],
                    attention=_vals_to_im(
                        torch.zeros(len(feats), 1).to(
                            device
                        ),  # placeholder for initial call
                        coords_norm,
                    ).squeeze(-1),
                    default_slide_mpp=default_slide_mpp,
                    cell_size_um=stride_um,
                )

                attention = None
                for ax, (pos_idx, category) in zip(
                    axs[1, :], enumerate(model.categories)
                ):
                    ax: Axes
                    top2 = scores.topk(2)
                    # Calculate the distance of the "hot" class
                    # to the class with the highest score apart from the hot class
                    category_support = torch.where(
                        top2.indices[..., 0] == pos_idx,
                        scores[..., pos_idx] - top2.values[..., 1],
                        scores[..., pos_idx] - top2.values[..., 0],
                    )  # shape: [tile]
                    assert ((category_support >= -1) & (category_support <= 1)).all()

                    # So, if we have a pixel with scores (.4, .4, .2) and would want to get the heat value for the first class,
                    # we would get a neutral color, because it is matched with the second class
                    # But if our scores were (.4, .3, .3), it would be red,
                    # because now our class is .1 above its nearest competitor

                    attention = torch.where(
                        top2.indices[..., 0] == pos_idx,
                        gradcam[..., pos_idx] / gradcam.max(),
                        (
                            others := gradcam[
                                ..., list(set(range(len(model.categories))) - {pos_idx})
                            ]
                            .max(-1)
                            .values
                        )
                        / others.max(),
                    )  # shape: [tile]

                    category_score = (
                        category_support * attention / attention.max()
                    )  # shape: [tile]
                    category_score_for_color = _normalize_signed_scores(
                        category_score
                    )

                    score_im = cast(
                        np.ndarray,
                        plt.get_cmap(_HEATMAP_CMAPS["classification"])(
                            _vals_to_im(
                                category_score_for_color.unsqueeze(-1) / 2 + 0.5,
                                coords_norm,
                            )
                            .squeeze(-1)
                            .cpu()
                            .detach()
                            .numpy()
                        ),
                    )

                    score_im[..., -1] = (
                        (
                            _vals_to_im(attention.unsqueeze(-1), coords_norm).squeeze(
                                -1
                            )
                            > 0
                        )
                        .cpu()
                        .numpy()
                    )

                    # The methylated signed map already contains both binary classes.
                    if pos_idx == methylated_idx and caption_gt is not None:
                        combined_fig = _create_methylation_figure(
                            thumb=thumb,
                            score_im=score_im,
                            ground_truth=caption_gt,
                            predicted=category_names[highest_prob_class_idx].capitalize(),
                            predicted_score=slide_score[highest_prob_class_idx].item(),
                            opacity=opacity,
                        )
                        try:
                            combined_fig.savefig(
                                plots_dir / f"combined-methylation-{h5_path.stem}.png",
                                dpi=300,
                                bbox_inches="tight",
                            )
                        finally:
                            plt.close(combined_fig)

                    ax.imshow(score_im)
                    ax.set_title(f"{category} {slide_score[pos_idx].item():1.2f}")
                    _add_heatmap_colorbar(fig, ax, "classification")
                    target_size = np.array(score_im.shape[:2][::-1]) * 8

                    Image.fromarray(np.uint8(score_im * 255)).resize(
                        tuple(target_size), resample=Image.Resampling.NEAREST
                    ).save(
                        raw_dir
                        / f"{h5_path.stem}-{category}={slide_score[pos_idx]:0.2f}.png"
                    )

                    # Create and save overlay to raw folder
                    overlay = _create_overlay(
                        thumb=thumb, score_im=score_im, alpha=opacity
                    )
                    Image.fromarray(overlay).save(
                        raw_dir / f"raw-overlay-{h5_path.stem}-{category}.png"
                    )

                    # Create and save plotted overlay to plots folder
                    overlay_fig, overlay_ax = _create_plotted_overlay(
                        thumb=thumb,
                        score_im=score_im,
                        category=category,
                        slide_score=slide_score[pos_idx].item(),
                        alpha=opacity,
                        task="classification",
                    )
                    overlay_fig.savefig(
                        plots_dir / f"overlay-{h5_path.stem}-{category}.png",
                        dpi=150,
                        bbox_inches="tight",
                    )
                    plt.close(overlay_fig)

                    # Only extract tiles for the highest probability class
                    if pos_idx == highest_prob_class_idx:
                        _export_ranked_tiles(
                            slide=slide,
                            tiles_dir=tiles_dir,
                            stem=h5_path.stem,
                            label=category,
                            tile_scores=category_score,
                            coords_tile_slide_px=coords_tile_slide_px,
                            tile_size_slide_px=tile_size_slide_px,
                            topk=topk,
                            bottomk=bottomk,
                        )

                assert attention is not None, (
                    "attention should have been set in the for loop above"
                )

                # Save thumbnail to raw folder
                Image.fromarray(thumb).save(raw_dir / f"thumbnail-{h5_path.stem}.png")

                for ax in axs.ravel():
                    ax.axis("off")

                # Save overview plot to plots folder
                fig.tight_layout()
                fig.savefig(plots_dir / f"overview-{h5_path.stem}.png")
                plt.close(fig)

            case "regression":
                slide_score = slide_score.item()

                relevance = _single_tile_relevance(
                    model=model.model,
                    feats=feats,
                    coords=coords_um,
                    relevance_method=relevance_method,
                    model_name=model.hparams.get("model_name"),
                )
                tile_relevance = relevance / relevance.max().clamp(min=1e-8)
                gradcam_2d = _vals_to_im(
                    _normalize_sequential_scores(relevance), coords_norm
                ).squeeze(-1).detach()

                # --- Colormap + alpha identical to classification ---
                score_im = plt.get_cmap(_HEATMAP_CMAPS["regression"])(
                    gradcam_2d.cpu().numpy()
                )  # RGBA colormap
                alpha_mask = _vals_to_im(relevance, coords_norm).squeeze(-1)
                score_im[..., -1] = (alpha_mask > 0).cpu().numpy().astype(np.float32)

                # --- Save raw RGBA heatmap (no background) ---
                target_size = np.array(score_im.shape[:2][::-1]) * 8
                Image.fromarray(np.uint8(score_im * 255)).resize(
                    tuple(target_size), resample=Image.Resampling.NEAREST
                ).save(raw_dir / f"{h5_path.stem}-heatmap.png")

                # --- Thumbnail (for overlay and overview) ---
                thumb = _get_thumb_array(
                    slide=slide,
                    attention=_vals_to_im(torch.zeros(len(feats), 1), coords_norm),
                    default_slide_mpp=default_slide_mpp,
                    cell_size_um=stride_um,
                )
                Image.fromarray(thumb).save(raw_dir / f"thumbnail-{h5_path.stem}.png")

                # --- Overlay (RGBA + tissue) ---
                overlay = _create_overlay(thumb=thumb, score_im=score_im, alpha=opacity)
                Image.fromarray(overlay).save(
                    raw_dir / f"raw-overlay-{h5_path.stem}.png"
                )

                # --- Plotted overlay with title + legend ---
                overlay_fig, overlay_ax = _create_plotted_overlay(
                    thumb=thumb,
                    score_im=score_im,
                    category="regression",
                    slide_score=slide_score,
                    alpha=opacity,
                    task="regression",
                )
                overlay_fig.savefig(
                    plots_dir / f"overlay-{h5_path.stem}.png",
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close(overlay_fig)

                # --- Overview (side-by-side thumbnail + overlay, white BG) ---
                fig, axs = plt.subplots(1, 2, figsize=(12, 6), facecolor="white")
                axs[0].imshow(thumb)
                axs[0].set_title("Thumbnail")
                axs[1].imshow(overlay)
                axs[1].set_title(f"Prediction Heatmap ({slide_score:.3f})")
                _add_heatmap_colorbar(fig, axs[1], "regression")
                for ax in axs:
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(
                    plots_dir / f"overview-{h5_path.stem}.png",
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close(fig)

                _export_ranked_tiles(
                    slide=slide,
                    tiles_dir=tiles_dir,
                    stem=h5_path.stem,
                    label="regression",
                    tile_scores=tile_relevance,
                    coords_tile_slide_px=coords_tile_slide_px,
                    tile_size_slide_px=tile_size_slide_px,
                    topk=topk,
                    bottomk=bottomk,
                )

            case "survival":
                slide_score = slide_score.item()

                relevance = _single_tile_relevance(
                    model=model.model,
                    feats=feats,
                    coords=coords_um,
                    relevance_method=relevance_method,
                    model_name=model.hparams.get("model_name"),
                )
                tile_relevance = relevance / relevance.max().clamp(min=1e-8)
                gradcam_2d = _vals_to_im(
                    _normalize_sequential_scores(relevance), coords_norm
                ).squeeze(-1).detach()

                # --- Use sequential colormap for GradCAM relevance scores ---
                # GradCAM shows tile-level relevance for the survival prediction
                # Use Reds colormap to show magnitude of relevance (higher = more relevant)
                score_im = plt.get_cmap(_HEATMAP_CMAPS["survival"])(
                    gradcam_2d.cpu().numpy()
                )  # RGBA colormap
                alpha_mask = _vals_to_im(relevance, coords_norm).squeeze(-1)
                score_im[..., -1] = (
                    (alpha_mask > 0).cpu().numpy().astype(np.float32)
                )

                # --- Save raw RGBA heatmap (no background) ---
                target_size = np.array(score_im.shape[:2][::-1]) * 8
                Image.fromarray(np.uint8(score_im * 255)).resize(
                    tuple(target_size), resample=Image.Resampling.NEAREST
                ).save(raw_dir / f"{h5_path.stem}-heatmap.png")

                # --- Thumbnail (for overlay and overview) ---
                thumb = _get_thumb_array(
                    slide=slide,
                    attention=_vals_to_im(torch.zeros(len(feats), 1), coords_norm),
                    default_slide_mpp=default_slide_mpp,
                    cell_size_um=stride_um,
                )
                Image.fromarray(thumb).save(raw_dir / f"thumbnail-{h5_path.stem}.png")

                # --- Overlay (RGBA + tissue) ---
                overlay = _create_overlay(thumb=thumb, score_im=score_im, alpha=opacity)
                Image.fromarray(overlay).save(
                    raw_dir / f"raw-overlay-{h5_path.stem}.png"
                )

                # --- Plotted overlay with title + legend ---
                overlay_fig, overlay_ax = _create_plotted_overlay(
                    thumb=thumb,
                    score_im=score_im,
                    category="survival",
                    slide_score=slide_score,
                    alpha=opacity,
                    task="survival",
                )
                overlay_fig.savefig(
                    plots_dir / f"overlay-{h5_path.stem}.png",
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close(overlay_fig)

                # --- Overview (side-by-side thumbnail + overlay, white BG) ---
                fig, axs = plt.subplots(1, 2, figsize=(12, 6), facecolor="white")
                axs[0].imshow(thumb)
                axs[0].set_title("Thumbnail")
                axs[1].imshow(overlay)
                axs[1].set_title(f"Prediction Heatmap ({slide_score:.3f})")
                _add_heatmap_colorbar(fig, axs[1], "survival")
                for ax in axs:
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(
                    plots_dir / f"overview-{h5_path.stem}.png",
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close(fig)

                _export_ranked_tiles(
                    slide=slide,
                    tiles_dir=tiles_dir,
                    stem=h5_path.stem,
                    label="survival",
                    tile_scores=tile_relevance,
                    coords_tile_slide_px=coords_tile_slide_px,
                    tile_size_slide_px=tile_size_slide_px,
                    topk=topk,
                    bottomk=bottomk,
                )
    finally:
        slide.close()


def heatmaps_(
    *,
    feature_dir: Path,
    wsi_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    slide_paths: Iterable[Path] | None,
    device: DeviceLikeType,
    default_slide_mpp: SlideMPP | None,
    opacity: float,
    # top tiles
    topk: int,
    bottomk: int,
    relevance_method: Literal["gradcam", "attention_rollout"] = "gradcam",
    training_config: TrainConfig | None = None,
) -> None:
    # Collect slides to generate heatmaps for
    if slide_paths is not None:
        wsis_to_process = (wsi_dir / slide for slide in slide_paths)
    else:
        wsis_to_process = (
            p for ext in supported_extensions for p in wsi_dir.glob(f"**/*{ext}")
        )

    for wsi_path in wsis_to_process:
        h5_path = feature_dir / wsi_path.with_suffix(".h5").name

        if not h5_path.exists():
            _logger.info(f"could not find matching h5 file at {h5_path}. Skipping...")
            continue

        slide_output_dir = output_dir / h5_path.stem
        # Create organized folder structure
        plots_dir = slide_output_dir / "plots"
        raw_dir = slide_output_dir / "raw"
        tiles_dir = slide_output_dir / "tiles"

        for dir_path in [plots_dir, raw_dir, tiles_dir]:
            dir_path.mkdir(exist_ok=True, parents=True)

        _logger.info(f"creating heatmaps for {wsi_path.name}")
        try:
            _generate_heatmaps_for_slide(
                wsi_path=wsi_path,
                h5_path=h5_path,
                checkpoint_path=checkpoint_path,
                plots_dir=plots_dir,
                raw_dir=raw_dir,
                tiles_dir=tiles_dir,
                device=device,
                default_slide_mpp=default_slide_mpp,
                opacity=opacity,
                topk=topk,
                bottomk=bottomk,
                relevance_method=relevance_method,
                training_config=training_config,
            )
        except openslide.OpenSlideError as exc:
            _logger.warning(
                "skipping %s due to OpenSlide read error: %s",
                wsi_path.name,
                exc,
            )