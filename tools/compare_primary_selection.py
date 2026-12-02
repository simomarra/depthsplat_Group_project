"""Shared plotting helpers for the selection inspection commands."""
import re
import numpy as np
import matplotlib.pyplot as plt


def natural_key(value):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', str(value))]


def plot_images(label, primary, secondary, paths, names):
    primary = np.asarray(primary)
    secondary = np.asarray(secondary)
    fig, axes = plt.subplots(len(primary), 1 + secondary.shape[1],
                             figsize=(12, 3 * len(primary)), squeeze=False)
    for row, (index, supports) in enumerate(zip(primary, secondary)):
        for col, selected in enumerate([index, *supports]):
            axes[row, col].imshow(plt.imread(paths[selected]))
            axes[row, col].set_title(
                f'{"Primary" if col == 0 else "Secondary"}: {names[selected]}')
            axes[row, col].axis('off')
    fig.suptitle(label)
    fig.tight_layout()
    return fig


def plot_positions(positions, selections):
    positions = np.asarray(positions)
    fig = plt.figure(figsize=(7 * len(selections), 6))
    for panel, (label, primary, secondary) in enumerate(selections, 1):
        ax = fig.add_subplot(1, len(selections), panel, projection='3d')
        ax.plot(*positions.T, color='gray', alpha=.5, label='Trajectory')
        primary, secondary = np.asarray(primary), np.asarray(secondary)
        ax.scatter(*positions[primary].T, color='tab:orange', label='Primary')
        if secondary.size:
            ax.scatter(*positions[secondary.ravel()].T, color='tab:blue',
                       marker='^', label='Secondary')
            for index, supports in zip(primary, secondary):
                for source in supports:
                    ax.plot(*positions[[index, source]].T,
                            color='tab:blue', linestyle='--', alpha=.4)
        center = (positions.min(0) + positions.max(0)) / 2
        radius = max(float(np.ptp(positions, axis=0).max()) * .55, 1e-6)
        for setter, coordinate in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setter(coordinate - radius, coordinate + radius)
        ax.set_box_aspect((1, 1, 1))
        ax.set(xlabel='World X', ylabel='World Y', zlabel='World Z', title=label)
        ax.legend()
    fig.tight_layout()
    return fig
