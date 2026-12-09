import numpy as np

from reform.text import clue_dropout, parse_clues, render, word_dropout_variants


def test_parse_source_sentences():
    c = parse_clues("one small white round polyp, located in left of the image")
    assert (c.count, c.size, c.colour, c.shape, c.zones, c.normal) == (1, "small", "white", "round", ((None, "left"),), False)
    c = parse_clues("a meningioma tumor is visible in the center left region")
    assert c.finding == "meningioma" and c.zones == (("center", "left"),)
    c = parse_clues("one small circle-shaped irregular malignant tumor at the top in the breast ultrasound image.")
    assert (c.shape, c.margin, c.finding, c.zones) == ("circle", "irregular", "malignant", (("top", None),))


def test_normal_sentence_is_kept():
    c = parse_clues("no tumor is visible in this brain MRI")
    assert c.normal
    assert render(c, "brain") == c.text


def test_render_styles_are_wording_independent():
    a = parse_clues("Two large brown oval skin melanomas located in the top right of the image")
    b = parse_clues("two large brown oval lesions, top right")
    assert render(a, "skin") == render(b, "skin") == "two large brown oval skin melanoma located in top right of the image"


def test_clue_dropout_is_seeded():
    t = "one small white round polyp, located in left of the image"
    p = {"location": 0.5, "other": 0.5}
    assert clue_dropout(t, "polyp", np.random.default_rng(1), p) == clue_dropout(t, "polyp", np.random.default_rng(1), p)


def test_word_dropout_keeps_negations():
    for v in word_dropout_variants("no polyp is visible", 20, 0.9, 3):
        assert "no" in v.split()
