"""Plain helpers shared by several test modules (`from tests.helpers import ...`)."""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from birdy.species import Bank, load_bank
from birdy.store import Store


def add_photo(store: Store, when: datetime, score: int = 100, *, shape=(60, 80), fill: int = 0, motion_box=None) -> int:
    """Write a flat JPEG (`shape` = (h, w), grey level `fill`) where the store keeps the photo for `when`,
    then add the capture row (status pending). Returns the capture id; the photo is at
    `store.photo_path_for(when)[0]`."""
    abs_path, rel = store.photo_path_for(when)
    cv2.imwrite(str(abs_path), np.full((*shape, 3), fill, np.uint8))
    return store.add_capture(when, rel, score, motion_box=motion_box)


def make_bank(tmp_path: Path, ids=(1, 2, 3)) -> Bank:
    """A 3-species name bank at tmp_path/bank.npz: Black Redstart, European Robin, Eurasian Hoopoe,
    embedded as the unit vectors e1, e2, e3 of a 4-d space."""
    p = tmp_path / "bank.npz"
    np.savez(p, ids=np.array(ids, np.int32), latin=np.array(["Phoenicurus ochruros", "Erithacus rubecula", "Upupa epops"]),
             common=np.array(["Black Redstart", "European Robin", "Eurasian Hoopoe"]), emb=np.eye(3, 4, dtype=np.float16),
             logit_scale=np.float32(100.0), model=np.str_("x"), prompt=np.str_("p"))
    return load_bank(p)
