import torch

from unisupermimic_g1.visual.evaluation import crossed_all_on_feet, last_four_checkpoint_mean


def test_official_crossing_predicate_and_checkpoint_average():
    result = crossed_all_on_feet(
        torch.tensor([2, 1, 0, 0]),
        torch.tensor([2, 1, 1, 0]),
        torch.tensor([True, False, True, True]),
    )
    assert result.tolist() == [True, False, False, False]
    assert last_four_checkpoint_mean({"clock": [1.0, 2.0, 3.0, 5.0, 9.0]}) == {"clock": 4.75}
