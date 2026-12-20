"""draws everything onto a frame. used by both the opencv preview and the Qt HUD.

background stuff first, main tracks last so their labels end up on top.
"""

from __future__ import annotations

import numpy as np

from argus.ui.overlay import draw_ai_objects, draw_albums, draw_extra_tracks, draw_tracks


def annotate(view: np.ndarray, pipeline, tracks, t_capture: float) -> None:
    """draws onto `view` in place."""
    if pipeline.open_vocab is not None:
        draw_extra_tracks(view, pipeline.extra_tracks)
    if pipeline.ai_objects:
        draw_ai_objects(view, pipeline.ai_objects)
    if pipeline.albums:
        draw_albums(view, [m for m, _ in pipeline.albums.values()])
    for layer in getattr(pipeline, "extra_layers", ()):   # pose, signals etc plug in here
        layer(view, pipeline, tracks, t_capture)
    draw_tracks(view, tracks, t_capture)
