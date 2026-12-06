"""Class-weighted classification loss for RT-DETR.

Ultralytics' YOLO loss multiplies its per-class BCE term by `model.class_weights`
(set by the trainer from `compute_class_weights`), but
`RTDETRDetectionModel.init_criterion` builds a plain `RTDETRDetectionLoss`
that never reads those weights -- so the project's class-balanced hook had no
effect on RT-DETR. This module gives RT-DETR the same semantics as YOLO: the
element-wise classification loss (varifocal when there are matched targets,
focal otherwise, BCE as fallback) is multiplied by w_c along the class axis
before the usual reduction. With all weights equal to 1 it reproduces the
stock loss exactly (tested).

The model subclass lives here, at module level, because Ultralytics pickles
the whole model into last.pt / best.pt; loading those checkpoints therefore
needs this repository on the Python path (true for every entry point here).
"""

import torch
import torch.nn.functional as F
from torch import nn
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.nn.tasks import RTDETRDetectionModel


class ClassWeightedRTDETRLoss(RTDETRDetectionLoss):
    """RTDETRDetectionLoss whose classification term is weighted per class (None = stock behaviour)."""

    def __init__(self, nc: int = 80, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(nc=nc, **kwargs)
        if class_weights is not None and class_weights.numel() != nc:
            raise ValueError(f"class_weights has {class_weights.numel()} entries, expected nc={nc}")
        self.class_weights = class_weights

    def _get_loss_class(self, pred_scores, targets, gt_scores, num_gts, postfix=""):
        if self.class_weights is None:
            return super()._get_loss_class(pred_scores, targets, gt_scores, num_gts, postfix)
        bs, nq = pred_scores.shape[:2]
        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)
        one_hot = one_hot[..., :-1]
        gt_scores = gt_scores.view(bs, nq, 1) * one_hot
        weights = self.class_weights.to(device=pred_scores.device, dtype=torch.float32).view(1, 1, -1)

        if self.fl:
            if num_gts and self.vfl:
                elementwise = _varifocal_elementwise(pred_scores, gt_scores, one_hot, self.vfl.gamma, self.vfl.alpha)
            else:
                elementwise = _focal_elementwise(pred_scores, one_hot.float(), self.fl.gamma, self.fl.alpha)
            loss_cls = (elementwise * weights).mean(1).sum() / (max(num_gts, 1) / nq)
        else:
            bce = nn.BCEWithLogitsLoss(reduction="none")(pred_scores.float(), gt_scores.float())
            loss_cls = (bce * weights).mean(1).sum()
        return {f"loss_class{postfix}": loss_cls.squeeze() * self.loss_gain["class"]}


def _varifocal_elementwise(pred, gt_score, label, gamma: float, alpha: float) -> torch.Tensor:
    """Ultralytics' VarifocalLoss before its `.mean(1).sum()` reduction."""
    weight = alpha * pred.sigmoid().pow(gamma) * (1 - label) + gt_score * label
    return F.binary_cross_entropy_with_logits(pred.float(), gt_score.float(), reduction="none") * weight


def _focal_elementwise(pred, label, gamma: float, alpha) -> torch.Tensor:
    """Ultralytics' FocalLoss before its `.mean(1).sum()` reduction."""
    loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
    prob = pred.sigmoid()
    p_t = label * prob + (1 - label) * (1 - prob)
    loss = loss * (1.0 - p_t) ** gamma
    alpha = torch.as_tensor(alpha, device=pred.device, dtype=pred.dtype)
    if (alpha > 0).any():
        loss = loss * (label * alpha + (1 - label) * (1 - alpha))
    return loss


class ClassWeightedRTDETRModel(RTDETRDetectionModel):
    """RT-DETR whose criterion uses `self.class_weights` at every loss call.

    The weights are refreshed on each call, not only when the criterion is
    built: AutoBatch (batch: -1) calls model.loss *before* the trainer sets
    class_weights, and the stock model caches that first criterion forever,
    which would train an unweighted model labelled class-balanced.
    """

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is not None:
            self.criterion.class_weights = getattr(self, "class_weights", None)
        return super().loss(batch, preds)

    def init_criterion(self):
        nc = getattr(self, "nc", None) or self.yaml["nc"]  # the trainer sets .nc; the yaml holds it before that
        return ClassWeightedRTDETRLoss(nc=nc, use_vfl=True, class_weights=getattr(self, "class_weights", None))
