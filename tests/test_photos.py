"""Choice of the ordinary photos for the joint run, and the documented argument order of the retention script."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import coco_photos  # noqa: E402
import mirage_retention  # noqa: E402


def test_choice_is_fixed_and_ignores_the_order_of_the_list():
    ids = list(range(1000))
    chosen = coco_photos.choose(ids, 50)
    assert chosen == coco_photos.choose(ids[::-1], 50)
    assert len(set(chosen)) == 50


def test_score_accepts_names_after_the_folder():
    args = mirage_retention.p.parse_intermixed_args(["score", "--coco", "x", "base", "mirage_ft"])
    assert (args.command, args.names) == ("score", ["base", "mirage_ft"])
