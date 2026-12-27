"""Observation projection metadata. Safe to import in Gate and spawn workers."""

OBS_UNITS_LAYOUTS = ("legacy", "nearest_14_10")
OBS_UNITS_COLUMNS = (16, 18)
OBS_CITIES_COLUMNS = (16, 20)
OBS_CITIES_LAYOUTS = ("legacy", "cap_reserve_1")


def validate_units_columns(columns):
    if type(columns) is not int or columns not in OBS_UNITS_COLUMNS:
        raise ValueError(f"Unknown obs_units_columns: {columns!r}")
    return columns


def validate_cities_columns(columns):
    if type(columns) is not int or columns not in OBS_CITIES_COLUMNS:
        raise ValueError(f"Unknown obs_cities_columns: {columns!r}")
    return columns


def validate_layout(layout):
    if layout not in OBS_UNITS_LAYOUTS:
        raise ValueError(f"Unknown obs_units_layout: {layout!r}")
    return layout


def with_layout(config, layout):
    """Pin even legacy policies independently of the simulator default."""
    config = dict(config)
    config["obs_units_layout"] = validate_layout(layout)
    return config


def validate_cities_layout(layout):
    if layout not in OBS_CITIES_LAYOUTS:
        raise ValueError(f"Unknown obs_cities_layout: {layout!r}")
    return layout


def with_layouts(config, units_layout="legacy", cities_layout="legacy"):
    config = with_layout(config, units_layout)
    config["obs_cities_layout"] = validate_cities_layout(cities_layout)
    return config
