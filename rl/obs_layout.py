"""Observation projection metadata. Safe to import in Gate and spawn workers."""

OBS_UNITS_LAYOUTS = ("legacy", "nearest_14_10")


def validate_layout(layout):
    if layout not in OBS_UNITS_LAYOUTS:
        raise ValueError(f"Unknown obs_units_layout: {layout!r}")
    return layout


def with_layout(config, layout):
    """Copy per policy so a mixed panel never changes another policy's input."""
    config = dict(config)
    if validate_layout(layout) == "legacy":
        config.pop("obs_units_layout", None)
    else:
        config["obs_units_layout"] = layout
    return config
