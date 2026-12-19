import pandas as pd

from rca.data.splits import normal_training_metadata


def test_leave_one_zone_out_preprocessing_excludes_heldout_zone():
    meta = pd.DataFrame({
        "kind": ["normal", "normal", "normal", "anomalous"],
        "zone": ["A", "B", "In motion", "A"],
        "uid": [0, 1, 2, 3],
    })
    normal = normal_training_metadata(meta, "lozo_A")
    assert normal.uid.tolist() == [1, 2]


def test_episode_cv_preprocessing_uses_only_normal_examples():
    meta = pd.DataFrame({
        "kind": ["normal", "anomalous", "normal"],
        "zone": ["A", "A", "B"],
        "uid": [0, 1, 2],
    })
    normal = normal_training_metadata(meta, "cv0")
    assert normal.uid.tolist() == [0, 2]
