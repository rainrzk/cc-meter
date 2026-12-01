"""Exact monotone linear calibration with the five-axis network frozen."""
import hashlib
import numpy as np
import torch
from scipy.optimize import lsq_linear


def axis_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.axes.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def effective_l2(head_l2, batch_size, job_count, total_weight):
    """Express the joint job objective as weighted mean square plus ridge."""
    if (not np.isfinite([head_l2, batch_size, job_count, total_weight]).all()
            or head_l2 < 0 or min(batch_size, job_count, total_weight) <= 0):
        raise ValueError('Invalid objective scaling')
    return 2 * batch_size * job_count * head_l2 / total_weight


def fit_frozen_cc(model, axes, targets, *, sample_weight=None, l2=0.001):
    """Fit five nonnegative coefficients and one unrestricted intercept.

    Only the CC module changes. The detached features must come from this
    frozen checkpoint in evaluation mode. Labels and weights are supplied by
    the caller's training partition; this routine does not select data.
    """
    x = axes.detach().cpu().numpy() if torch.is_tensor(axes) else np.asarray(axes)
    y = targets.detach().cpu().numpy() if torch.is_tensor(targets) else np.asarray(targets)
    x = np.array(x, dtype=np.float64, copy=True)
    y = np.array(y, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[1] != 5 or y.shape != (len(x),) or not len(x):
        raise ValueError('Expected nonempty N by 5 features and N targets')
    weight = np.ones(len(x)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if (weight.shape != (len(x),) or not np.isfinite(weight).all()
            or (weight < 0).any() or weight.sum() <= 0):
        raise ValueError('Invalid sample weights')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(l2) or l2 < 0:
        raise ValueError('Features, targets and ridge must be finite')
    before_digest = axis_digest(model)
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    model.eval()
    head = model.cc
    old_state = {key: value.detach().clone() for key, value in head.state_dict().items()}
    def parameters():
        return (head.weights.detach().cpu().double().numpy(),
                float(head.bias.detach().cpu()))
    def statistics(w, b):
        residual = x @ w + b - y
        mse = float(np.average(residual ** 2, weights=weight))
        return dict(weighted_mse=mse, weighted_mae=float(np.average(abs(residual), weights=weight)),
                    mae=float(abs(residual).mean()), objective=mse + l2 * float(w @ w),
                    weights=w.tolist(), bias=b)
    before = statistics(*parameters())
    scale = np.sqrt(weight / weight.sum())
    design = np.column_stack((x, np.ones(len(x)))) * scale[:, None]
    penalty = np.zeros((5, 6))
    penalty[:, :5] = np.eye(5) * np.sqrt(l2)
    result = lsq_linear(np.vstack((design, penalty)), np.r_[y * scale, np.zeros(5)],
                        bounds=(np.r_[np.zeros(5), -np.inf], np.full(6, np.inf)), tol=1e-12)
    if not result.success:
        raise RuntimeError(result.message)
    coefficients = torch.as_tensor(result.x[:5], dtype=head.raw_weights.dtype,
                                   device=head.raw_weights.device).clamp_min(1e-8)
    with torch.no_grad():
        head.raw_weights.copy_(coefficients + torch.log(-torch.expm1(-coefficients)))
        head.bias.copy_(head.bias.new_tensor(result.x[5]))
    after = statistics(*parameters())
    accepted = after['objective'] <= before['objective'] + 1e-9
    if not accepted:
        head.load_state_dict(old_state)
        after = statistics(*parameters())
    after_digest = axis_digest(model)
    if before_digest != after_digest or any(p.grad is not None for p in model.axes.parameters()):
        raise RuntimeError('The axis network changed during CC calibration')
    return dict(stage='frozen_cc_calibration', rows=len(x), l2=float(l2),
                method='bounded weighted least squares', solver='scipy.optimize.lsq_linear',
                before=before, after=after, accepted=accepted,
                five_axis_parameters_unchanged=True, axis_sha256=after_digest,
                feature_rank=int(np.linalg.matrix_rank(design)),
                design_condition_number=(float(np.linalg.cond(design))
                                         if np.isfinite(np.linalg.cond(design)) else None),
                cc_inputs='five raw axis outputs only',
                selection='same weighted squared-error and ridge objective; no per-chart overrides')

