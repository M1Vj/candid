"""Synthetic autograd regressions; no downloaded models or experiment results."""
import pytest
import torch
from candid.losses import set_loss


def require_cpu_log_softmax(dtype):
    """Skip only a missing upstream CPU dtype kernel, before testing set_loss."""
    try:
        torch.log_softmax(torch.zeros(1, 2, dtype=dtype, device='cpu'), dim=1)
    except RuntimeError as exc:
        if dtype == torch.float16 and str(exc) == (
            "\"log_softmax_lastdim_kernel_impl\" not implemented for 'Half'"
        ):
            pytest.skip('This Torch CPU runtime lacks float16 log_softmax')
        raise


def inputs(batch=2, targets=2, requires_grad=True, dtype=torch.float32):
    gen = torch.Generator().manual_seed(613)
    opt = torch.randn(batch, 3, 4, generator=gen, dtype=dtype, requires_grad=requires_grad)
    logits = torch.randn(batch, 4, generator=gen, dtype=dtype, requires_grad=requires_grad)
    idx = torch.arange(targets).expand(batch, targets)
    emb = torch.randn(batch, targets, 4, generator=gen, dtype=dtype)
    return opt, logits, idx, emb


@pytest.mark.parametrize('solver', ['exact', 'greedy', 'fixed'])
@pytest.mark.parametrize('match_cost', ['cosine', 'exact', 'idf'])
@pytest.mark.parametrize('weight', [0.0, 0.5])
def test_backward_reaches_options_and_logits(solver, match_cost, weight):
    opt, logits, idx, emb = inputs()
    result = set_loss(opt, logits, idx, emb, solver=solver, match_cost=match_cost,
                      lambda_brier=weight, pred_strings=[['a', 'b', 'c']]*2,
                      target_strings=[['a', 'b']]*2)
    for val in result.values():
        assert isinstance(val, torch.Tensor) and val.ndim == 0
        assert torch.isfinite(val)
    result['loss'].backward()
    for x in (opt, logits):
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert torch.count_nonzero(x.grad) > 0
    assert torch.count_nonzero(logits.grad[:, -1]) == 0  # existing abstain exclusion


@pytest.mark.parametrize('key,input_index', [('cls',1), ('emb',0), ('brier',1)])
def test_each_component_retains_its_gradient(key, input_index):
    data = inputs()
    result = set_loss(*data, solver='fixed')
    result[key].backward()
    gradient = data[input_index].grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) > 0


@pytest.mark.parametrize('batch,targets', [(0,2), (2,0)])
def test_existing_empty_semantics_are_differentiable(batch, targets):
    data = inputs(batch=batch, targets=targets)
    result = set_loss(*data, solver='fixed')
    result['loss'].backward()
    assert data[0].grad is not None and data[1].grad is not None
    assert all(torch.isfinite(v) for v in result.values())
    assert result['cls'].item() == result['emb'].item() == 0
    if batch == 0:
        assert result['loss'].item() == 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_no_grad_evaluation_and_explicit_logging(dtype):
    with torch.no_grad():
        result = set_loss(*inputs(dtype=dtype), solver='fixed')
    assert all(not value.requires_grad for value in result.values())
    assert all(isinstance(value.detach().item(), float) for value in result.values())


def test_fixed_assignment_gradient_matches_central_difference():
    data = inputs(dtype=torch.float64)
    result = set_loss(*data, solver='fixed')
    result['loss'].backward()
    for which, position in [(0,(0,0,0)), (1,(0,0))]:
        eps = 1e-3  # embedding path intentionally normalizes in float32
        values = []
        for delta in [-eps, eps]:
            changed = [x.detach().clone() for x in data]
            changed[which][position] += delta
            values.append(set_loss(*changed, solver='fixed')['loss'].item())
        numerical = (values[1] - values[0]) / (2*eps)
        assert data[which].grad[position].item() == pytest.approx(numerical, abs=2e-4, rel=2e-3)


def test_one_synthetic_gradient_step_reduces_same_fixed_objective():
    data = inputs()
    before = set_loss(*data, solver='fixed')['loss']
    before.backward()
    with torch.no_grad():
        data[0].sub_(0.01 * data[0].grad)
        data[1].sub_(0.01 * data[1].grad)
    after = set_loss(*data, solver='fixed')['loss']
    assert after.item() < before.item()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('batch', [1000, 10000])
def test_low_precision_accumulation_preserves_uniform_batch_mean(dtype, batch):
    require_cpu_log_softmax(dtype)
    # Float16 total sums can overflow; bfloat16 totals stop incrementing early.
    opt = torch.tensor([[[1.,0.], [0.,1.]]], dtype=dtype).repeat(batch,1,1).requires_grad_()
    logits = torch.zeros(batch,3,dtype=dtype,requires_grad=True)
    idx = torch.zeros(batch,1,dtype=torch.long)
    emb = torch.tensor([[[1.,0.]]],dtype=dtype).repeat(batch,1,1)
    result = set_loss(opt,logits,idx,emb,solver='fixed')
    expected_cls = -torch.log_softmax(logits.detach()[0,:2],dim=0)[0].item()
    assert result['cls'].item() == pytest.approx(expected_cls,rel=3e-4)
    assert result['brier'].item() == pytest.approx(0.5,abs=1e-6)
    assert result['emb'].item() == pytest.approx(0.0,abs=1e-6)
    result['loss'].backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(opt.grad).all()


def test_finite_half_logits_do_not_poison_zero_initializer():
    require_cpu_log_softmax(torch.float16)
    # Sum(logp)*0 would create inf*0 even though each log-probability is finite.
    opt = torch.ones(200,2,2,requires_grad=True)
    logits = torch.tensor([[0.,-1000.,0.]],dtype=torch.float16).repeat(200,1).requires_grad_()
    idx = torch.zeros(200,1,dtype=torch.long)
    emb = torch.ones(200,1,2)
    result=set_loss(opt,logits,idx,emb,solver='fixed')
    assert all(torch.isfinite(v) for v in result.values())
    result['loss'].backward()
    assert torch.isfinite(logits.grad).all()
