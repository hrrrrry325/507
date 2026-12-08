"""Read-only HW8 PyTorch audit, with no modifications to the notebook.

Windows notebook path can be supplied as argv[1]; WSL default is used otherwise.
Run in WSL:
/mnt/c/Users/24500/Desktop/507/.venv/bin/python /mnt/c/Users/24500/Desktop/507/hw/hw8/review_work/torch/review_torch.py
"""
import itertools
import json
import math
import pathlib
import random
import sys

import torch
import torch.nn as nn

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                    '/mnt/c/Users/24500/Desktop/507/hw/hw8/hw8.ipynb')
notebook = json.loads(path.read_text(encoding='utf-8'))
namespace = {}
for cell_index in (19, 22):
    exec(compile(''.join(notebook['cells'][cell_index]['source']),
                 f'hw8.ipynb:cell-{cell_index}', 'exec'), namespace)
LogisticRegression = namespace['LogisticRegression']
neg_log = namespace['neg_log']
for test_cell_index in (20, 23):
    exec(compile(''.join(notebook['cells'][test_cell_index]['source']),
                 f'hw8.ipynb:cell-{test_cell_index}', 'exec'), namespace)

torch.manual_seed(507)
random.seed(507)
counts = {'model_checks': 0, 'nll_exhaustive_cases': 0,
          'nll_random_cases': 0, 'gradient_checks': 0}
diagnostics = []

def check(condition, message):
    if not condition:
        raise AssertionError(message)


model = LogisticRegression()
check(isinstance(model, nn.Module), 'Module inheritance')
check(type(model.w) is nn.Parameter, 'w Parameter type')
check(type(model.b) is nn.Parameter, 'b Parameter type')
check(model.w.shape == (6, 1), 'w shape')
check(model.b.shape == (1,), 'b shape')
check(model.w.dtype == torch.float32 and model.b.dtype == torch.float32, 'init dtype')
check(torch.all(model.w == 1) and torch.all(model.b == 1), 'ones initialization')
check(set(dict(model.named_parameters())) == {'w', 'b'}, 'registered parameters')
check(model.w.requires_grad and model.b.requires_grad, 'learnable parameters')
counts['model_checks'] += 9

for dtype in (torch.float32, torch.float64):
    for n in (0, 1, 2, 6, 17, 1000):
        model = LogisticRegression().to(dtype=dtype)
        for scale in (0., 0.1, 1., 100.):
            x = torch.randn(n, 6, dtype=dtype) * scale
            pred = model(x)
            expected = torch.sigmoid(x.sum(dim=1, keepdim=True) + 1)
            check(pred.shape == (n, 1), 'prediction shape')
            check(pred.dtype == dtype, 'prediction dtype')
            check(torch.allclose(pred, expected), 'prediction formula')
            check(torch.all((pred >= 0) & (pred <= 1)), 'prediction range')
            counts['model_checks'] += 4
        # Output must use current parameters and remain connected to autograd.
        with torch.no_grad():
            model.w.copy_(torch.arange(6, dtype=dtype).view(6, 1) / 10)
            model.b.fill_(-0.3)
        x = torch.randn(n, 6, dtype=dtype, requires_grad=True)
        pred = model(x)
        expected = torch.sigmoid(x @ model.w + model.b)
        check(torch.equal(pred, expected), 'current parameter use')
        pred.sum().backward()
        common = pred.detach() * (1 - pred.detach())
        check(torch.allclose(model.w.grad, x.detach().T @ common), 'model w gradient')
        check(torch.allclose(model.b.grad, common.sum().view(1)), 'model b gradient')
        check(torch.allclose(x.grad, common @ model.w.detach().T), 'model input gradient')
        counts['gradient_checks'] += 3
        counts['model_checks'] += 1


def scalar_nll(ys, ps):
    terms = []
    for y, p in zip(ys, ps):
        if y == 1:
            terms.append(math.inf if p == 0 else -math.log(p))
        else:
            terms.append(math.inf if p == 1 else -math.log1p(-p))
    return math.fsum(terms)


# Every assignment for N <= 3 over an explicitly stated probability grid.
# Endpoint losses are +infinity only for the impossible observed outcome.
for dtype in (torch.float32, torch.float64):
    grid = (0., 0.01, 0.25, 0.5, 0.75, 0.99, 1.)
    for n in range(4):
        for ys in itertools.product((0, 1), repeat=n):
            for ps in itertools.product(grid, repeat=n):
                y = torch.tensor(ys, dtype=dtype).reshape(n, 1)
                p = torch.tensor(ps, dtype=dtype).reshape(n, 1)
                actual = neg_log(y, p)
                # Reference uses actual rounded tensor values, not decimal literals.
                expected = scalar_nll(ys, p.flatten().tolist())
                check(actual.ndim == 0, 'NLL scalar shape')
                check(actual.dtype == dtype, 'NLL dtype')
                if math.isinf(expected):
                    check(math.isinf(actual.item()) and actual.item() > 0,
                          f'NLL expected +inf for {ys}, {ps}')
                else:
                    tolerance = 2e-6 if dtype == torch.float32 else 1e-12
                    check(math.isclose(actual.item(), expected,
                                       rel_tol=tolerance, abs_tol=tolerance),
                          f'NLL mismatch {dtype}, {ys}, {ps}: {actual.item()} != {expected}')
                counts['nll_exhaustive_cases'] += 1

for dtype in (torch.float32, torch.float64):
    for n in (0, 1, 2, 7, 100, 1000):
        for repetition in range(30):
            ys = torch.randint(0, 2, (n, 1), dtype=torch.int64)
            # Test integer, boolean, and floating-point binary labels.
            for label_dtype in (torch.int64, torch.bool, dtype):
                y = ys.to(label_dtype)
                p = (torch.rand(n, 1, dtype=dtype) * 0.98 + 0.01).requires_grad_()
                actual = neg_log(y, p)
                expected = scalar_nll(ys.flatten().tolist(), p.detach().flatten().tolist())
                tolerance = 3e-6 if dtype == torch.float32 else 1e-12
                check(math.isclose(actual.item(), expected,
                                   rel_tol=tolerance, abs_tol=tolerance), 'random NLL')
                actual.backward()
                yf = ys.to(dtype)
                expected_grad = torch.where(ys == 1, -1/p.detach(), 1/(1-p.detach()))
                check(torch.allclose(p.grad, expected_grad,
                                     rtol=tolerance, atol=tolerance), 'NLL probability gradient')
                counts['nll_random_cases'] += 1
                counts['gradient_checks'] += 1

for dtype in (torch.float32, torch.float64):
    # Endpoints with certain correct labels should have finite loss and gradient.
    y = torch.tensor([[0], [1]], dtype=dtype)
    p = torch.tensor([[0.], [1.]], dtype=dtype, requires_grad=True)
    loss = neg_log(y, p)
    loss.backward()
    check(loss.item() == 0, 'certain correct predictions have zero loss')
    check(torch.equal(p.grad, torch.tensor([[1.], [-1.]], dtype=dtype)),
          'correct endpoint gradients')
    counts['gradient_checks'] += 1
    diagnostics.append({'kind': 'correct_endpoints', 'dtype': str(dtype),
                        'loss': loss.item(), 'gradient': p.grad.tolist()})

    # Mathematical +inf for incorrect certain predictions is expected.
    y = torch.tensor([[1], [0]], dtype=dtype)
    p = torch.tensor([[0.], [1.]], dtype=dtype, requires_grad=True)
    loss = neg_log(y, p)
    loss.backward()
    diagnostics.append({'kind': 'wrong_endpoints_expected_infinite', 'dtype': str(dtype),
                        'loss': loss.item(), 'gradient': p.grad.tolist()})

    # Distinguish standalone probability-NLL correctness from pipeline saturation.
    for logit, label in ((100., 0.), (-1000., 1.), (100., 1.), (-1000., 0.)):
        z = torch.tensor([[logit]], dtype=dtype, requires_grad=True)
        y = torch.tensor([[label]], dtype=dtype)
        p = torch.sigmoid(z)
        loss = neg_log(y, p)
        loss.backward()
        stable = torch.nn.functional.binary_cross_entropy_with_logits(
            z.detach(), y, reduction='sum')
        diagnostics.append({'kind': 'sigmoid_pipeline', 'dtype': str(dtype),
                            'logit': logit, 'label': label, 'probability': p.item(),
                            'loss': loss.item(), 'logit_gradient': z.grad.item(),
                            'stable_logits_nll': stable.item()})

    model = LogisticRegression().to(dtype=dtype)
    x = torch.full((1, 6), 10., dtype=dtype)
    y = torch.zeros((1, 1), dtype=dtype)
    p = model(x)
    loss = neg_log(y, p)
    loss.backward()
    diagnostics.append({'kind': 'actual_model_finite_input_saturation',
                        'dtype': str(dtype), 'x': x.tolist(), 'label': y.item(),
                        'logit': (x @ model.w + model.b).item(),
                        'probability': p.item(), 'loss': loss.item(),
                        'weight_gradients': model.w.grad.tolist(),
                        'bias_gradient': model.b.grad.tolist()})

print(json.dumps({'status': 'PASS', 'torch_version': torch.__version__,
                  'counts': counts, 'diagnostics': diagnostics}, indent=2))
