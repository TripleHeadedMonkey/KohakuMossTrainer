from PIL import Image
from kohakumoss_data.config import DataConfig
from kohakumoss_data.loader import Loader
from kohakumoss_data.grouped_caption import GroupedMossDataset



def test_grouped_caption_views(tmp_path):
    root = tmp_path
    data = root / "two-synthetic-images"
    data.mkdir(exist_ok=True)
    for i, (word, colour) in enumerate((("green", "green"), ("blue", "blue"))):
        Image.new("RGB", (180, 130), colour).save(data / f"{i}.png")
        (data / f"{i}.txt").write_text(
            f"Mode: Photography\nPrompt: A woman kneels beside a bench.\n\nShe wears a {word} jacket.\n", encoding="utf-8"
        )
    spec = {"enabled": True, "views": [{"resolution": 64, "caption": "tags"}, {"resolution": 96, "caption": "original"}, {"resolution": 128, "caption": "condensed"}]}
    cfg = DataConfig(datasets=[{"source": "folder", "path": str(data), "txt_as": "nl"}],
                     target_area=128**2, resolution_mode="square_crop", batching="count",
                     batch_size=1, grad_acc=3, caption_variants=1, text_drop=0.0,
                     token_budget="estimate", num_workers=0, pin_memory=False, text_cache="off",
                     latent_cache="off", caption={"template": "nl"}, cache_dir=str(root / "catalog"))
    def loader():
        return Loader(GroupedMossDataset(cfg, spec), num_workers=0, pin_memory=False)
    first = loader().dataset
    for step in (0, 1):
        indices = range(step*3, step*3+3)
        batches = [first.materialize(i) for i in indices]
        plans = [first.planner.plan(i, 0, 1).items[0] for i in indices]
        assert len({b.ids.item() for b in batches}) == 1
        assert len({(p.crop_ltrb, p.flip) for p in plans}) == 1
        assert [tuple(b.pixels[0].shape[:2]) for b in batches] == [(64,64),(96,96),(128,128)]
        assert "kneeling" in batches[0].prompts[0] and "Prompt:" not in batches[0].prompts[0]
        assert "Prompt:" in batches[1].prompts[0] and "She wears" in batches[1].prompts[0]
        assert "Prompt:" in batches[2].prompts[0] and "jacket" in batches[2].prompts[0]
    reopened = loader().dataset
    assert reopened.planner.plan(3, 0, 1) == first.planner.plan(3, 0, 1)
    assert reopened.materialize(3).prompts == first.materialize(3).prompts
