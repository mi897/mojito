"""Where in the workspace a network's tip error is large: a grid of reachable targets and the error at each.

Planar arms only (all joint axes about y): the map is over the x-z plane the tip moves in.
"""
import numpy as np


def reachable_grid(limb, link_lengths, cells: int = 60, samples: int = 200000, seed: int = 0, margin: float = 0.05):
    """Target positions on a regular grid over the x-z plane, and which grid cells the arm can reach.

    Reachable means a joint setting inside the limits puts the tip in the cell: ``samples`` joint settings are drawn
    uniformly inside the limits and pushed through forward kinematics, and a cell counts if at least one tip lands in it.
    Cells the sampling misses at the very edge of the workspace are therefore left out (so the map slightly under-covers the
    edge), but no cell is included that the arm cannot reach.

    Returns ``(x_edges, z_edges, targets (cells, cells, 3), reachable (cells, cells))`` with ``targets[row, column]`` the
    cell centre at z index ``row`` and x index ``column`` (y is 0), so ``imshow(..., origin="lower")`` draws it upright.
    """
    rng = np.random.default_rng(seed)
    limits = np.asarray(limb.limits, dtype=float)
    joint_angles = rng.uniform(limits[:, 0], limits[:, 1], size=(samples, len(limits)))
    lengths = np.broadcast_to(np.asarray(link_lengths, dtype=float), (samples, len(link_lengths)))
    tips = np.asarray(limb.forward(joint_angles, lengths))
    low = tips[:, [0, 2]].min(axis=0) - margin * np.ptp(tips[:, [0, 2]], axis=0)
    high = tips[:, [0, 2]].max(axis=0) + margin * np.ptp(tips[:, [0, 2]], axis=0)
    x_edges, z_edges = np.linspace(low[0], high[0], cells + 1), np.linspace(low[1], high[1], cells + 1)
    counts, _, _ = np.histogram2d(tips[:, 2], tips[:, 0], bins=[z_edges, x_edges])
    x_centres, z_centres = (x_edges[:-1] + x_edges[1:]) / 2, (z_edges[:-1] + z_edges[1:]) / 2
    targets = np.zeros((cells, cells, 3))
    targets[..., 0] = x_centres[None, :]
    targets[..., 2] = z_centres[:, None]
    return x_edges, z_edges, targets, counts > 0


def tip_error_mm(limb, link_lengths, joint_angles, targets):
    """Distance in millimetres between where ``joint_angles`` put the tip (forward kinematics) and ``targets``.

    ``joint_angles`` (..., dof), ``targets`` (..., 3). This is the loss the networks are trained on, in millimetres.
    """
    lengths = np.broadcast_to(np.asarray(link_lengths, dtype=float), joint_angles.shape[:-1] + (len(link_lengths),))
    tips = np.asarray(limb.forward(joint_angles, lengths))
    return np.linalg.norm(tips - targets, axis=-1) * 1000


# Which two axes a slice shows, and which one is held fixed: "side" is the x-z plane (y held), "top" is the x-y plane (z held).
SLICE_AXES = {"side": (0, 2, 1), "top": (0, 1, 2)}


def reachable_slice(limb, link_lengths, plane: str, cells: int = 60, samples: int = 400000, seed: int = 0, margin: float = 0.05):
    """Like ``reachable_grid`` for a limb that moves in 3D: a grid over one plane through its workspace.

    ``plane`` is ``"side"`` (x-z, at the median y of the reachable tips) or ``"top"`` (x-y, at the median z). A cell counts as
    reachable if a sampled tip lands in it within half a cell of the plane, so the map is a thin slice of the workspace, not its
    projection. Edge cells the sampling misses are left out, and a few cells next to the edge may sit slightly beyond reach (the
    slab is half a cell thick); neither changes what the map shows. Returns ``(first_edges, second_edges, targets, reachable,
    held_value)``: ``targets[row, column]`` has the second axis at ``row`` and the first at ``column``, the held axis at ``held_value``.
    """
    first, second, held = SLICE_AXES[plane]
    rng = np.random.default_rng(seed)
    limits = np.asarray(limb.limits, dtype=float)
    joint_angles = rng.uniform(limits[:, 0], limits[:, 1], size=(samples, len(limits)))
    lengths = np.broadcast_to(np.asarray(link_lengths, dtype=float), (samples, len(link_lengths)))
    tips = np.asarray(limb.forward(joint_angles, lengths))
    held_value = float(np.median(tips[:, held]))
    plane_tips = tips[:, [first, second]]
    low = plane_tips.min(axis=0) - margin * np.ptp(plane_tips, axis=0)
    high = plane_tips.max(axis=0) + margin * np.ptp(plane_tips, axis=0)
    first_edges, second_edges = np.linspace(low[0], high[0], cells + 1), np.linspace(low[1], high[1], cells + 1)
    half_cell = (high[1] - low[1]) / cells / 2
    near = np.abs(tips[:, held] - held_value) <= half_cell
    counts, _, _ = np.histogram2d(tips[near, second], tips[near, first], bins=[second_edges, first_edges])
    first_centres, second_centres = (first_edges[:-1] + first_edges[1:]) / 2, (second_edges[:-1] + second_edges[1:]) / 2
    targets = np.full((cells, cells, 3), held_value)
    targets[..., first] = first_centres[None, :]
    targets[..., second] = second_centres[:, None]
    return first_edges, second_edges, targets, counts > 0, held_value
