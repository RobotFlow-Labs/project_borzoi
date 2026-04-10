from pathlib import Path

from anima_borzoi.data import enumerate_mm_uav_sequences


def test_mm_uav_sequence_indexer(tmp_path: Path):
    seq = tmp_path / "train" / "0001"
    (seq / "rgb_frame").mkdir(parents=True)
    (seq / "ir_frame").mkdir(parents=True)
    (seq / "event_frame").mkdir(parents=True)
    indexed = enumerate_mm_uav_sequences(tmp_path)
    assert len(indexed) == 1
    assert indexed[0].event_dir is not None
