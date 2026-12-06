"""Class-weighted RT-DETR loss: identical to the stock loss at w = 1, and weights actually reach it."""

import pytest
import torch
from ultralytics.models.utils.loss import RTDETRDetectionLoss

from src.losses.rtdetr_class_weighted import ClassWeightedRTDETRLoss, ClassWeightedRTDETRModel

NC = 4


def _inputs(seed=0, bs=2, nq=6):
    g = torch.Generator().manual_seed(seed)
    pred = torch.randn(bs, nq, NC, generator=g)
    targets = torch.randint(0, NC + 1, (bs, nq), generator=g)  # NC = background
    gt_scores = torch.rand(bs, nq, generator=g)
    return pred, targets, gt_scores


@pytest.mark.parametrize("num_gts,use_vfl,use_fl", [(5, True, True), (0, True, True), (5, False, True), (5, False, False)])
def test_unit_weights_reproduce_stock_loss(num_gts, use_vfl, use_fl):
    pred, targets, gt_scores = _inputs()
    stock = RTDETRDetectionLoss(nc=NC, use_vfl=use_vfl, use_fl=use_fl)
    weighted = ClassWeightedRTDETRLoss(nc=NC, use_vfl=use_vfl, use_fl=use_fl, class_weights=torch.ones(NC))
    a = stock._get_loss_class(pred, targets, gt_scores, num_gts)["loss_class"]
    b = weighted._get_loss_class(pred, targets, gt_scores, num_gts)["loss_class"]
    assert b.item() == pytest.approx(a.item(), rel=1e-5)


def test_no_weights_falls_back_to_stock():
    pred, targets, gt_scores = _inputs(1)
    stock = RTDETRDetectionLoss(nc=NC, use_vfl=True)._get_loss_class(pred, targets, gt_scores, 3)["loss_class"]
    plain = ClassWeightedRTDETRLoss(nc=NC, use_vfl=True)._get_loss_class(pred, targets, gt_scores, 3)["loss_class"]
    assert plain.item() == pytest.approx(stock.item(), rel=1e-6)


def test_weight_scales_only_its_class_column():
    pred, targets, gt_scores = _inputs(2)
    base = ClassWeightedRTDETRLoss(nc=NC, use_vfl=True, class_weights=torch.ones(NC))
    heavier = ClassWeightedRTDETRLoss(nc=NC, use_vfl=True, class_weights=torch.tensor([1.0, 1.0, 3.0, 1.0]))
    only_c2 = ClassWeightedRTDETRLoss(nc=NC, use_vfl=True, class_weights=torch.tensor([0.0, 0.0, 1.0, 0.0]))
    l_base, l_heavy, l_c2 = (m._get_loss_class(pred, targets, gt_scores, 4)["loss_class"].item()
                             for m in (base, heavier, only_c2))
    assert l_heavy == pytest.approx(l_base + 2 * l_c2, rel=1e-5)  # linear in the class-2 term


def test_wrong_number_of_weights_raises():
    with pytest.raises(ValueError, match="nc=4"):
        ClassWeightedRTDETRLoss(nc=NC, class_weights=torch.ones(3))


def test_model_criterion_reads_class_weights():
    model = ClassWeightedRTDETRModel("rtdetr-l.yaml", nc=NC, verbose=False)
    assert model.init_criterion().class_weights is None
    model.class_weights = torch.tensor([0.5, 2.0, 1.0, 1.5])
    assert torch.equal(model.init_criterion().class_weights, model.class_weights)


def test_weights_set_after_an_early_loss_call_still_reach_the_criterion():
    """AutoBatch calls model.loss before the trainer sets class_weights; the cached criterion must pick them up."""
    model = ClassWeightedRTDETRModel("rtdetr-l.yaml", nc=NC, verbose=False)
    model.criterion = model.init_criterion()  # what an early loss() call leaves behind
    assert model.criterion.class_weights is None
    model.class_weights = torch.tensor([0.5, 2.0, 1.0, 1.5])
    try:
        model.loss({"img": torch.zeros(1, 3, 64, 64)}, preds=None)
    except Exception:
        pass  # the forward on a dummy batch may fail; only the weight refresh before it matters
    assert torch.equal(model.criterion.class_weights, model.class_weights)
