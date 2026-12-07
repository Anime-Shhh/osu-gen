"""Style conditioning from the osu! API: table, tag inputs and dropout, style guidance, the faster style group."""
import unittest

import torch

from src.v3.data import style_table as S
from src.v3.models.placement import PlacementModel, sample as g_sample
from src.v3.models.rhythm import RhythmModel
from src.v3.train.data import style_tensors
from src.v3.train.loop import _param_groups
from tests.v3.test_mappers import PATTERNS
from tests.v3.test_models import _placement_batch, _rhythm_batch

KW = dict(K=4, n_dur=8, n_sv=3, d=64, depth=2, heads=4, frontend_width=32, attr_dim=8, cond_dim=32)


def _row(sha, split="train", creator="Host", diff="Insane", **kw):
    return {"chart_sha256": sha, "split": split, "rhythm_ok": True, "creator": creator, "diff_name": diff, **kw}


class TableTest(unittest.TestCase):
    def setUp(self):
        self.rows = [_row(f"a{i}") for i in range(3)]                                   # owner 10, three charts
        self.rows += [_row("g0", diff="Old Name's Extra"), _row("g1", diff="Old Name's Insane"),   # guest owner 20
                      _row("c0"), _row("v0", split="val"),
                      _row("t0", synthetic=True, parent_chart_sha256="a1")]
        jumps, keys, clean = 1, 2, 3
        self.api = {"tags": {"1": "skillset/jumps", "2": "additions/keysounds", "3": "style/clean"},
                    "charts": {"a0": {"owners": [10], "tags": [[jumps, 5], [clean, 9]]},
                               "a1": {"owners": [10], "tags": [[jumps, 3], [keys, 4]]},
                               "a2": {"owners": [10], "tags": [[clean, 2]]},
                               "g0": {"owners": [20], "tags": [[jumps, 2]]}, "g1": {"owners": [20], "tags": []},
                               "c0": {"owners": [10, 20], "tags": [[clean, 2]]},
                               "v0": {"owners": [20], "tags": [[jumps, 7]]}}}

    def test_build(self):
        t = S.build(self.rows, self.api, {10: "Host", 20: "New Name"}, min_mapper_charts=2, min_tag_charts=2)
        self.assertEqual(t["mappers"]["names"], ["Host", "New Name"])
        self.assertEqual(t["mappers"]["train_charts"], [3, 2])       # the collab chart counts for nobody
        self.assertEqual(t["tags"]["names"], ["skillset/jumps", "style/clean"])   # keysounds never seen by the model
        c = t["charts"]
        self.assertEqual(c["a0"], [1, [2, 1]])                       # most voted first
        self.assertEqual(c["a1"], [1, [1]])
        self.assertEqual(c["c0"], [0, [2]])                          # collab: no mapper, tags kept
        self.assertEqual(c["v0"], [2, [1]])                          # held-out charts get labels too
        self.assertEqual(c["t0"], c["a1"])                           # teacher variant: the parent's
        self.assertEqual(S.mapper_id(t, "new name"), 2)
        self.assertEqual(S.mapper_id(t, "Old Name"), 2)              # the name the charts credit
        self.assertEqual(S.tag_ids(t, ["jumps", "style/clean", " "]), [1, 2])
        with self.assertRaises(KeyError):
            S.tag_ids(t, ["keysounds"])
        with self.assertRaises(KeyError):
            S.mapper_id(t, "nobody")

    def test_min_counts(self):
        t = S.build(self.rows, self.api, {}, min_mapper_charts=3, min_tag_charts=4)
        self.assertEqual(t["mappers"]["names"], ["10"])
        self.assertEqual(t["tags"]["names"], [])
        self.assertEqual(t["charts"]["g0"], [0, []])


class InputsTest(unittest.TestCase):
    def test_collate_pads_tags(self):
        out = style_tensors([{"cond": {"mapper": 2, "tags": [3, 1]}}, {"cond": {"mapper": 0, "tags": []}},
                             {"cond": {}}])
        self.assertEqual(out["mapper"].tolist(), [2, 0, 0])
        self.assertEqual(out["tags"].tolist(), [[3, 1], [0, 0], [0, 0]])
        self.assertEqual(style_tensors([{"cond": {}}])["tags"].shape, (1, 1))

    def test_tags_start_as_the_base_model_and_drop_one_by_one(self):
        torch.manual_seed(0)
        base = RhythmModel(PATTERNS, **KW).eval()
        tuned = RhythmModel(PATTERNS, **KW, n_mappers=4, n_tags=5).eval()
        missing, _ = tuned.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(sorted(missing), ["mapper_embed.weight", "tag_embed.weight"])
        b = _rhythm_batch()
        b["tags"] = torch.tensor([[2, 4], [0, 0]])
        self.assertTrue(torch.allclose(base.condition(b), tuned.condition(b)))
        with torch.no_grad():
            tuned.tag_embed.weight[2] += 1.0
            tuned.tag_embed.weight[4] += 2.0
        c = tuned.condition(b)
        torch.testing.assert_close(c[0] - base.condition(b)[0], torch.full((32,), 3.0))
        torch.testing.assert_close(c[1], base.condition(b)[1])
        one = tuned.condition(b, {"tags": torch.tensor([[True, False], [True, True]])})
        torch.testing.assert_close(one[0] - base.condition(b)[0], torch.full((32,), 1.0))
        none = tuned.condition(b, {"tags": torch.tensor([False, True])})
        torch.testing.assert_close(none[0], base.condition(b)[0])
        self.assertEqual(tuned.tag_embed.weight[0].abs().sum().item(), 0.0)      # padding stays zero

    def test_training_keep_masks(self):
        from src.v3.train.stage_rhythm import style_keep
        torch.manual_seed(0)
        keep = style_keep({}, {"tags": torch.ones(4000, 3, dtype=torch.long)}, "cpu")["tags"]
        self.assertEqual(tuple(keep.shape), (4000, 3))
        any_kept = keep.any(1).float().mean().item()
        self.assertAlmostEqual(any_kept, 0.5 * (1 - 0.25 ** 3), delta=0.03)
        self.assertEqual(style_keep({}, {}, "cpu"), {})


class GuidanceTest(unittest.TestCase):
    def test_style_scale_is_a_no_op_without_a_learned_style(self):
        torch.manual_seed(0)
        r = RhythmModel(PATTERNS, **KW, n_mappers=4, n_tags=5).eval()
        b = _rhythm_batch()
        b["mapper"], b["tags"] = torch.tensor([1, 2]), torch.tensor([[1], [3]])
        s1, _ = r.sample(b, steps=4, generator=torch.Generator().manual_seed(0))
        s3, _ = r.sample(b, steps=4, generator=torch.Generator().manual_seed(0), style_scale=3.0)
        self.assertTrue(torch.equal(s1["pattern"], s3["pattern"]))
        with torch.no_grad():
            r.mapper_embed.weight[1:] = torch.randn(4, 32) * 5
        s3, _ = r.sample(b, steps=4, generator=torch.Generator().manual_seed(0), style_scale=3.0)
        self.assertEqual(s3["pattern"].shape, s1["pattern"].shape)

        g = PlacementModel(d=64, depth=2, heads=4, frontend_width=32, cond_dim=32, n_mappers=4, n_tags=5).eval()
        pb = _placement_batch()
        pb["mapper"], pb["tags"] = torch.tensor([1, 2]), torch.tensor([[1], [3]])
        with torch.no_grad():
            for name, w in g.named_parameters():             # untrained weights: the adaLN layers start at zero
                if not name.startswith(("mapper_embed", "tag_embed")):
                    w.add_(torch.randn_like(w) * 0.05)
            a = g_sample(g, pb, steps=4, generator=torch.Generator().manual_seed(0), constrain=False)
            c = g_sample(g, pb, steps=4, generator=torch.Generator().manual_seed(0), constrain=False, style_scale=3.0)
            torch.testing.assert_close(a["head_px"], c["head_px"])
            g.mapper_embed.weight[1:] = torch.randn(4, 32) * 5
            c = g_sample(g, pb, steps=4, generator=torch.Generator().manual_seed(0), constrain=False, style_scale=3.0)
        self.assertFalse(torch.allclose(a["head_px"], c["head_px"]))


class OptimizerTest(unittest.TestCase):
    def test_style_rows_get_their_own_faster_group(self):
        m = RhythmModel(PATTERNS, **KW, n_mappers=4, n_tags=5)
        groups = _param_groups(m, 0.05, 30.0)
        self.assertEqual(len(groups), 3)
        self.assertEqual(groups[2]["lr_mult"], 30.0)
        self.assertEqual({id(p) for p in groups[2]["params"]}, {id(m.mapper_embed.weight), id(m.tag_embed.weight)})
        self.assertEqual(len(_param_groups(m, 0.05)), 2)                  # older runs resume with their groups
        total = sum(len(g["params"]) for g in groups)
        self.assertEqual(total, sum(1 for p in m.parameters() if p.requires_grad))


if __name__ == "__main__":
    unittest.main()
