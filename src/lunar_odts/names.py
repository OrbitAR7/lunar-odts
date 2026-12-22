"""Plain names of the tracking links, for reports, tables and figures.

The code, the cache file names and the JSON keys use the short architecture keys of :func:`lunar_odts.scenario.architecture`.
Everything written for a reader goes through :func:`arch_name`.
"""
import re

_ALONE = {"A1": "Earth stations", "A2": "GPS", "A3": "crosslinks", "A4": "lunar station"}
_COMBINED = dict(_ALONE, A1="Earth")
_KEY = re.compile(r"(A[1-4](?:\+A[1-4])*)(.*)", re.DOTALL)


def arch_name(key: str) -> str:
    """``"A1"`` -> ``"Earth stations"``, ``"A1+A3"`` -> ``"Earth + crosslinks"``. A suffix such as ``" (10 dB)"`` is
    kept, and a string that is not an architecture key is returned unchanged."""
    m = _KEY.fullmatch(key)
    if m is None:
        return key
    parts = m.group(1).split("+")
    table = _ALONE if len(parts) == 1 else _COMBINED
    return " + ".join(table[p] for p in parts) + m.group(2)


def arch_slug(key: str) -> str:
    """The plain name as part of a file name: ``"A1+A3"`` -> ``"earth_crosslinks"``."""
    return arch_name(key).lower().replace(" + ", "_").replace(" ", "_")
