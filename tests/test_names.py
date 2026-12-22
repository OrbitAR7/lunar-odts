"""Plain names of the tracking links."""
from lunar_odts.names import arch_name, arch_slug


def test_single_and_combined_names():
    assert arch_name("A1") == "Earth stations"
    assert arch_name("A1+A3") == "Earth + crosslinks"
    assert arch_name("A1+A2+A3+A4") == "Earth + GPS + crosslinks + lunar station"


def test_suffix_and_other_strings_are_kept():
    assert arch_name("A2 (10 dB)") == "GPS (10 dB)"
    assert arch_name("A1+A2+A3+A4 [station considered]") == "Earth + GPS + crosslinks + lunar station [station considered]"
    assert arch_name("S-ELFO") == "S-ELFO"


def test_file_name_part():
    assert arch_slug("A2+A3") == "gps_crosslinks"
