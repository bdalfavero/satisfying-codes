"""Tests for code_properties: CSS detection, weight enumerator, fingerprint."""

import stim

from encoded.code_properties import (
    fingerprint,
    is_css,
    weight_enumerator,
)

# [[4,2,2]] code: a known CSS code, generators XXXX and ZZZZ.
FOUR_TWO_TWO = [stim.PauliString("XXXX"), stim.PauliString("ZZZZ")]

# [[5,1,3]] perfect code: a known non-CSS code.
FIVE_ONE_THREE = [
    stim.PauliString("XZZXI"),
    stim.PauliString("IXZZX"),
    stim.PauliString("XIXZZ"),
    stim.PauliString("ZXIXZ"),
]


def test_is_css_422_true():
    assert is_css(FOUR_TWO_TWO) is True


def test_is_css_513_false():
    assert is_css(FIVE_ONE_THREE) is False


def test_is_css_mixed_generators_still_css():
    # A CSS code presented with a mixed generator: replace ZZZZ by (XXXX)(ZZZZ)
    # = YYYY. The group is unchanged and still CSS, even though no generator is
    # individually pure-X or pure-Z.
    mixed = [stim.PauliString("XXXX"), stim.PauliString("YYYY")]
    assert is_css(mixed) is True


def test_weight_enumerator_group_order_422():
    we = weight_enumerator(FOUR_TWO_TWO)
    n, k = 4, 2
    assert sum(we.values()) == 2 ** (n - k)


def test_weight_enumerator_group_order_513():
    we = weight_enumerator(FIVE_ONE_THREE)
    n, k = 5, 1
    assert sum(we.values()) == 2 ** (n - k)


def test_weight_enumerator_identity_422():
    we = weight_enumerator(FOUR_TWO_TWO)
    assert we[0] == 1


def test_weight_enumerator_identity_513():
    we = weight_enumerator(FIVE_ONE_THREE)
    assert we[0] == 1


def test_fingerprint_422():
    fp = fingerprint(FOUR_TWO_TWO)
    assert fp["n"] == 4
    assert fp["k"] == 2
    assert fp["is_css"] is True
    assert sum(fp["weight_enumerator"].values()) == 2 ** (fp["n"] - fp["k"])
    assert fp["weight_enumerator"][0] == 1


def test_fingerprint_513():
    fp = fingerprint(FIVE_ONE_THREE)
    assert fp["n"] == 5
    assert fp["k"] == 1
    assert fp["is_css"] is False
    assert sum(fp["weight_enumerator"].values()) == 2 ** (fp["n"] - fp["k"])
    assert fp["weight_enumerator"][0] == 1
