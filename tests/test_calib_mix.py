"""MGAA's mixed calibration set (``--calib-data wt2-alpaca``)."""
import torch

from qdrift.compress.recipe import CompressionRecipe
from qdrift.compress.runs import run_name
from qdrift.data import dataloader as dl


def _fake(monkeypatch):
    monkeypatch.setattr(dl, "_wikitext2_train_ids", lambda tok: list(range(0, 100000)))
    monkeypatch.setattr(dl, "_alpaca_ids", lambda tok: list(range(1000000, 1100000)))


def test_mix_is_equal_and_interleaved(monkeypatch):
    _fake(monkeypatch)
    chunks = dl.get_wt2_alpaca(8, 16, None, seed=3)
    assert len(chunks) == 8 and all(c.numel() == 16 for c in chunks)
    src = ["alpaca" if int(c[0]) >= 1000000 else "wiki" for c in chunks]
    assert src == ["wiki", "alpaca"] * 4


def test_wiki_half_is_prefix_of_wikitext_set(monkeypatch):
    _fake(monkeypatch)
    mixed = dl.get_wt2_alpaca(8, 16, None, seed=3)
    plain = dl._random_chunks(dl._wikitext2_train_ids(None), 8, 16, 3)
    assert all(torch.equal(a, b) for a, b in zip(mixed[0::2], plain[:4]))


def test_odd_count(monkeypatch):
    _fake(monkeypatch)
    chunks = dl.get_wt2_alpaca(5, 16, None, seed=0)
    src = ["alpaca" if int(c[0]) >= 1000000 else "wiki" for c in chunks]
    assert src.count("wiki") == 2 and src.count("alpaca") == 3


def test_default_recipe_unchanged_and_mixed_named():
    base = CompressionRecipe(nsamples=128, seqlen=1024, calib_data="wikitext2")
    assert "dataset" not in base.to_dict()["calibration"]
    mixed = CompressionRecipe(nsamples=128, seqlen=1024)
    assert mixed.calib_data == "wt2-alpaca"  # MGAA's mixed set is the default
    assert mixed.to_dict()["calibration"]["dataset"] == "wt2-alpaca"
    assert CompressionRecipe.from_dict(mixed.to_dict()).calib_data == "wt2-alpaca"
    assert CompressionRecipe.from_dict(base.to_dict()).calib_data == "wikitext2"
    assert "_c128x1024_" in run_name(base) and "_c128x1024wa_" in run_name(mixed)
    mixed.validate()
