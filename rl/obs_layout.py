"""Observation projection metadata. Safe to import in Gate and spawn workers."""

OBS_UNITS_LAYOUTS = ("legacy", "nearest_14_10")
OBS_CITIES_LAYOUTS = ("legacy", "cap_reserve_1")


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


def validate_cities_layout(layout):
    if layout not in OBS_CITIES_LAYOUTS:
        raise ValueError(f"Unknown obs_cities_layout: {layout!r}")
    return layout


def with_layouts(config, units_layout="legacy", cities_layout="legacy"):
    config = with_layout(config, units_layout)
    if validate_cities_layout(cities_layout) == "legacy":
        config.pop("obs_cities_layout", None)
    else:
        config["obs_cities_layout"] = cities_layout
    return config
