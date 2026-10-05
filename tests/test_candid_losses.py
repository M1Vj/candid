"""Match-cost solvers and cost terms (owned by the p02 lane).

Covers the critic's set-loss objection: the exact solver (scipy when
present, brute-force enumeration otherwise), the greedy path kept ONLY as
an explicitly quantified fallback, the fixed-diagonal no-matching control,
and the three match costs (exact string, embedding cosine, IDF overlap).
"""

import itertools

import torch

from candid.losses import (
    assign_targets_to_slots,
    build_match_cost,
    compute_idf,
    exact_assignment,
    exact_match_term,
    fixed_diagonal_assignment,
    greedy_assignment,
    hungarian_assignment,
    idf_overlap,
    set_loss,
)


def _brute_force(cost: torch.Tensor) -> list[int]:
    C = cost.detach().float()
    n, m = C.shape
    best, best_perm = None, None
    for perm in itertools.permutations(range(m), n):
        v = sum(float(C[i, perm[i]]) for i in range(n))
        if best is None or v < best:
            best, best_perm = v, list(perm)
    assert best_perm is not None
    return best_perm


def _cost_of(cost: torch.Tensor, assign: list[int]) -> float:
    return sum(float(cost[i, a]) for i, a in enumerate(assign))


def test_exact_matches_brute_force_k_le_8():
    # scipy exact == permutation enumeration on random square matrices.
    for trial in range(20):
        torch.manual_seed(1000 + trial)
        for n in (2, 4, 8):
            C = torch.rand(n, n) * 5.0
            assert exact_assignment(C) == _brute_force(C) or (
                abs(_cost_of(C, exact_assignment(C)) - _cost_of(C, _brute_force(C)))
                < 1e-6
            )


def test_exact_matches_brute_force_rectangular():
    torch.manual_seed(7)
    C = torch.rand(3, 6) * 5.0  # 3 rows, 6 cols
    assert abs(_cost_of(C, exact_assignment(C)) - _cost_of(C, _brute_force(C))) < 1e-6


def test_greedy_fallback_quantified():
    # Greedy is deterministic and never beats exact; on random matrices it
    # usually disagrees (which is why exact is the default solver).
    torch.manual_seed(0)
    agree, trials = 0, 60
    for t in range(trials):
        torch.manual_seed(t)
        C = torch.rand(4, 4) * 5.0
        g, e = greedy_assignment(C), exact_assignment(C)
        assert _cost_of(C, e) <= _cost_of(C, g) + 1e-6
        agree += g == e
    rate = agree / trials
    assert 0.0 <= rate < 1.0  # documents that greedy degrades
    # Greedy is deterministic: same input -> same output.
    torch.manual_seed(3)
    C = torch.rand(4, 5)
    assert greedy_assignment(C) == greedy_assignment(C)


def test_hungarian_backward_compat():
    cost = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    assert hungarian_assignment(cost) == [0, 1]


def test_fixed_diagonal_control():
    assert fixed_diagonal_assignment(3, 4) == [0, 1, 2]
    C = torch.tensor([[0.1, 5.0], [5.0, 0.1], [5.0, 5.0]])
    # fixed ignores costs: target j -> slot j regardless.
    assert assign_targets_to_slots(C, solver="fixed") == [0, 1]


def test_assign_targets_to_slots_rectangular():
    # K=4 slots, T=2 targets: distinct slots, minimum total cost.
    torch.manual_seed(11)
    C = torch.rand(4, 2)
    got = assign_targets_to_slots(C, solver="exact")
    assert len(got) == 2 and len(set(got)) == 2
    assert abs(_cost_of(C.T, got) - _cost_of(C.T, _brute_force(C.T))) < 1e-6
    g = assign_targets_to_slots(C, solver="greedy")
    assert len(set(g)) == 2
    assert _cost_of(C.T, got) <= _cost_of(C.T, g) + 1e-6


def test_exact_match_term():
    assert exact_match_term(" 18 ", "18.0") == 0.0
    assert exact_match_term("negative", "positive") == 1.0


def test_idf_overlap_bounds():
    assert idf_overlap("the cat sat", "the cat sat") == 1.0
    assert 0.0 <= idf_overlap("the cat", "a dog") <= 1.0
    idf = compute_idf(["the cat sat", "the dog ran", "a bird flew"])
    # 'sat' is rarer than 'the', so sharing 'sat' scores higher.
    assert idf_overlap("x sat", "y sat", idf) > idf_overlap("the x", "the y", idf)


def test_build_match_cost_kinds():
    torch.manual_seed(0)
    logp = torch.log_softmax(torch.zeros(2), dim=0)
    qn = torch.eye(2)
    tn = torch.eye(2)
    c_cos = build_match_cost("cosine", logp, qn, tn)
    assert c_cos.shape == (2, 2)
    assert float(c_cos[0, 0]) < float(c_cos[0, 1])  # matching pair cheaper
    c_ex = build_match_cost(
        "exact", logp, qn, tn,
        pred_strings=["yes", "no"], target_strings=["yes", "no"],
    )
    assert float(c_ex[0, 0]) < float(c_ex[0, 1])
    c_idf = build_match_cost(
        "idf", logp, qn, tn,
        pred_strings=["the cat sat", "a dog barked"],
        target_strings=["the cat sat", "a dog barked"],
    )
    assert float(c_idf[0, 0]) < float(c_idf[0, 1])


def test_set_loss_all_solvers_and_costs():
    torch.manual_seed(1)
    B, K, T, D = 2, 4, 2, 4
    opt = torch.randn(B, K, D)
    logits = torch.randn(B, K + 1)
    tgt_idx = torch.tensor([[0, 1], [2, 3]])
    tgt_emb = torch.randn(B, T, D)
    pred_s = [["yes no", "maybe x", "a b c", "d e f"]] * B
    tgt_s = [["yes no", "other"]] * B
    for solver in ("exact", "greedy", "fixed"):
        out = set_loss(opt, logits, tgt_idx, tgt_emb, solver=solver)
        assert set(out) == {"loss", "cls", "emb", "brier"}
        assert all(v >= 0.0 for v in out.values())
    for cost in ("exact", "idf"):
        out = set_loss(
            opt, logits, tgt_idx, tgt_emb, match_cost=cost,
            pred_strings=pred_s, target_strings=tgt_s,
        )
        assert set(out) == {"loss", "cls", "emb", "brier"}
