#!/usr/bin/env python
"""Visualize patches to verify preprocessing results.

Usage:
    python scripts/visualize_patches.py                          # Show random patches from all splits
    python scripts/visualize_patches.py --split test             # Show patches from specific split
    python scripts/visualize_patches.py --n 9 --cols 3           # Show 9 patches in 3 columns
    python scripts/visualize_patches.py --save output.png        # Save figure to file
    python scripts/visualize_patches.py --positive-only          # Show only patches with positive pixels
    python scripts/visualize_patches.py --negative-only          # Show only empty patches
    python scripts/visualize_patches.py --save-both prefix       # Save both positive and negative figures
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from marine_cnn.preprocessing.patcher import load_patch as _load_patch


def load_patch(patch_path: Path) -> dict:
    """Load a patch from .npz file and return as dict for visualization."""
    patch = _load_patch(patch_path)
    return {
        "image": patch.image,
        "mask": patch.mask,
        "source_image": patch.source_image,
        "row": patch.row,
        "col": patch.col,
        "path": patch_path,
    }


def normalize_for_display(image: np.ndarray, percentile: float = 2) -> np.ndarray:
    """Normalize image for display using percentile clipping."""
    low = np.percentile(image, percentile)
    high = np.percentile(image, 100 - percentile)
    image = np.clip(image, low, high)
    image = (image - low) / (high - low + 1e-8)
    return image


def get_rgb_composite(image: np.ndarray, rgb_bands: tuple = (3, 2, 1)) -> np.ndarray:
    """Extract RGB composite from multi-band image.

    Args:
        image: Array of shape (C, H, W)
        rgb_bands: Tuple of band indices for R, G, B (0-indexed)
                   Default (3, 2, 1) corresponds to B4, B3, B2 (true color)

    Returns:
        RGB array of shape (H, W, 3)
    """
    r, g, b = rgb_bands
    rgb = np.stack([image[r], image[g], image[b]], axis=-1)
    return normalize_for_display(rgb)


def visualize_patches(
    patches: list,
    n_cols: int = 4,
    figsize_per_patch: float = 3,
    rgb_bands: tuple = (3, 2, 1),
    save_path: str = None,
    show_info: bool = True,
    title: str = None,
):
    """Visualize a list of patches with their masks.

    Args:
        patches: List of patch dictionaries
        n_cols: Number of columns in the grid
        figsize_per_patch: Size of each patch subplot
        rgb_bands: Band indices for RGB composite
        save_path: If provided, save figure to this path
        show_info: Whether to show patch info in titles
        title: Optional title for the figure
    """
    n_patches = len(patches)
    n_rows = (n_patches + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols * 2,  # 2 columns per patch (image + mask)
        figsize=(figsize_per_patch * n_cols * 2, figsize_per_patch * n_rows),
        squeeze=False,
    )

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')

    for idx, patch in enumerate(patches):
        row = idx // n_cols
        col = (idx % n_cols) * 2

        # Get RGB composite
        rgb = get_rgb_composite(patch["image"], rgb_bands)
        mask = patch["mask"]

        # Plot image
        ax_img = axes[row, col]
        ax_img.imshow(rgb)
        ax_img.axis("off")
        if show_info:
            ax_img.set_title(f"Patch {patch['path'].stem.split('_')[1]}\n(r={patch['row']}, c={patch['col']})", fontsize=8)

        # Plot mask
        ax_mask = axes[row, col + 1]
        ax_mask.imshow(mask, cmap="gray", vmin=0, vmax=1)
        ax_mask.axis("off")
        pos_ratio = 100 * mask.sum() / mask.size
        ax_mask.set_title(f"Mask ({pos_ratio:.1f}% pos)", fontsize=8)

    # Hide empty subplots
    for idx in range(n_patches, n_rows * n_cols):
        row = idx // n_cols
        col = (idx % n_cols) * 2
        axes[row, col].axis("off")
        axes[row, col + 1].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
        plt.close()
    else:
        plt.show()


def filter_patches_by_mask(all_patches: list, positive_only: bool = False, negative_only: bool = False) -> list:
    """Filter patches by mask content.

    Args:
        all_patches: List of (patch_path, split) tuples
        positive_only: Keep only patches with positive mask pixels
        negative_only: Keep only patches with zero mask pixels

    Returns:
        Filtered list of (patch_path, split) tuples
    """
    if not positive_only and not negative_only:
        return all_patches

    filtered = []
    for patch_path, split in all_patches:
        data = np.load(patch_path)
        has_positive = data["mask"].sum() > 0

        if positive_only and has_positive:
            filtered.append((patch_path, split))
        elif negative_only and not has_positive:
            filtered.append((patch_path, split))

    return filtered


def main():
    parser = argparse.ArgumentParser(
        description="Visualize preprocessed patches",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Directory containing processed patches",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "test", "all"],
        default="all",
        help="Which split to visualize (default: all)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=8,
        help="Number of patches to show (default: 8)",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=4,
        help="Number of columns in grid (default: 4)",
    )
    parser.add_argument(
        "--index",
        type=int,
        nargs="+",
        help="Specific patch indices to show (overrides --n)",
    )
    parser.add_argument(
        "--rgb",
        type=int,
        nargs=3,
        default=[3, 2, 1],
        metavar=("R", "G", "B"),
        help="Band indices for RGB composite (0-indexed, default: 3 2 1 for true color)",
    )
    parser.add_argument(
        "--save",
        type=str,
        help="Save figure to file instead of displaying",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Select random patches instead of first N",
    )
    parser.add_argument(
        "--positive-only",
        action="store_true",
        help="Only show patches with positive mask pixels",
    )
    parser.add_argument(
        "--negative-only",
        action="store_true",
        help="Only show patches with empty masks (no positive pixels)",
    )
    parser.add_argument(
        "--save-both",
        type=str,
        metavar="PREFIX",
        help="Save both positive and negative figures with given prefix (e.g., 'output' -> 'output_positive.png', 'output_negative.png')",
    )

    args = parser.parse_args()

    # Check for conflicting options
    if args.positive_only and args.negative_only:
        print("Error: Cannot use both --positive-only and --negative-only")
        sys.exit(1)

    data_dir = Path(args.data_dir)

    # Find patch files
    if args.split == "all":
        splits = ["train", "val", "test"]
    else:
        splits = [args.split]

    all_patches = []
    for split in splits:
        split_dir = data_dir / split
        if split_dir.exists():
            patches = sorted(split_dir.glob("*.npz"))
            all_patches.extend([(p, split) for p in patches])

    if not all_patches:
        print(f"No patches found in {data_dir}")
        sys.exit(1)

    print(f"Found {len(all_patches)} patches total")

    rgb_bands = tuple(args.rgb)
    print(f"Using RGB bands: {rgb_bands} (0-indexed)")

    # Handle --save-both mode
    if args.save_both:
        prefix = args.save_both

        # Generate positive patches figure
        positive_patches = filter_patches_by_mask(all_patches, positive_only=True)
        print(f"\n{len(positive_patches)} patches have positive mask pixels")

        if positive_patches:
            if args.random:
                indices = np.random.choice(len(positive_patches), min(args.n, len(positive_patches)), replace=False)
            else:
                indices = range(min(args.n, len(positive_patches)))

            patches = []
            for idx in indices:
                patch_path, split = positive_patches[idx]
                patch = load_patch(patch_path)
                patch["split"] = split
                patches.append(patch)

            visualize_patches(
                patches,
                n_cols=args.cols,
                rgb_bands=rgb_bands,
                save_path=f"{prefix}_positive.png",
                title=f"Positive Patches (n={len(patches)})",
            )

        # Generate negative patches figure
        negative_patches = filter_patches_by_mask(all_patches, negative_only=True)
        print(f"{len(negative_patches)} patches have empty masks")

        if negative_patches:
            if args.random:
                indices = np.random.choice(len(negative_patches), min(args.n, len(negative_patches)), replace=False)
            else:
                indices = range(min(args.n, len(negative_patches)))

            patches = []
            for idx in indices:
                patch_path, split = negative_patches[idx]
                patch = load_patch(patch_path)
                patch["split"] = split
                patches.append(patch)

            visualize_patches(
                patches,
                n_cols=args.cols,
                rgb_bands=rgb_bands,
                save_path=f"{prefix}_negative.png",
                title=f"Negative Patches (n={len(patches)})",
            )

        return

    # Single figure mode
    # Filter patches if requested
    if args.positive_only:
        all_patches = filter_patches_by_mask(all_patches, positive_only=True)
        print(f"  {len(all_patches)} patches have positive mask pixels")
    elif args.negative_only:
        all_patches = filter_patches_by_mask(all_patches, negative_only=True)
        print(f"  {len(all_patches)} patches have empty masks")

    if not all_patches:
        print("No patches match the filter criteria")
        sys.exit(1)

    # Select patches
    if args.index:
        indices = args.index
    elif args.random:
        indices = np.random.choice(len(all_patches), min(args.n, len(all_patches)), replace=False)
    else:
        indices = range(min(args.n, len(all_patches)))

    # Load selected patches
    patches = []
    for idx in indices:
        patch_path, split = all_patches[idx]
        patch = load_patch(patch_path)
        patch["split"] = split
        patches.append(patch)
        print(f"  Loading: {split}/{patch_path.name}")

    # Determine title
    title = None
    if args.positive_only:
        title = f"Positive Patches (n={len(patches)})"
    elif args.negative_only:
        title = f"Negative Patches (n={len(patches)})"

    # Visualize
    visualize_patches(
        patches,
        n_cols=args.cols,
        rgb_bands=rgb_bands,
        save_path=args.save,
        title=title,
    )


if __name__ == "__main__":
    main()
