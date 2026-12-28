"""Executable verification checks for frontier mathematical and systems derivations."""
from collections import Counter
import heapq
import math
import numpy as np
import torch


def rank_bpe_encode(word_bytes, merges):
    ranks = {pair: idx for idx, pair in enumerate(merges)}
    symbols = [(b,) for b in word_bytes]
    while len(symbols) > 1:
        best = min(
            range(len(symbols) - 1),
            key=lambda i: ranks.get((symbols[i], symbols[i + 1]), math.inf),
        )
        pair = (symbols[best], symbols[best + 1])
        if pair not in ranks:
            break
        merged = symbols[best] + symbols[best + 1]
        symbols = symbols[:best] + [merged] + symbols[best + 2 :]
    return symbols


def replay_bpe_encode(word_bytes, merges):
    symbols = [(b,) for b in word_bytes]
    for left, right in merges:
        out, i = [], 0
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                out.append(left + right)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    return symbols


def unigram_em_step(corpus, probs):
    expected = Counter()
    total_nll = 0.0
    for word in corpus:
        n = len(word)
        alpha = [-math.inf] * (n + 1)
        alpha[0] = 0.0
        for j in range(1, n + 1):
            terms = [
                alpha[i] + math.log(probs[word[i:j]])
                for i in range(j)
                if word[i:j] in probs and probs[word[i:j]] > 0.0
            ]
            alpha[j] = float(torch.logsumexp(torch.tensor(terms, dtype=torch.float64), 0))
        beta = [-math.inf] * (n + 1)
        beta[n] = 0.0
        for i in range(n - 1, -1, -1):
            terms = [
                math.log(probs[word[i:j]]) + beta[j]
                for j in range(i + 1, n + 1)
                if word[i:j] in probs and probs[word[i:j]] > 0.0
            ]
            beta[i] = float(torch.logsumexp(torch.tensor(terms, dtype=torch.float64), 0))
        log_z = alpha[n]
        total_nll -= log_z
        for i in range(n):
            for j in range(i + 1, n + 1):
                piece = word[i:j]
                if piece in probs and probs[piece] > 0.0:
                    post = math.exp(alpha[i] + math.log(probs[piece]) + beta[j] - log_z)
                    expected[piece] += post
    norm = sum(expected.values())
    updated = {k: expected[k] / norm for k in probs}
    return updated, total_nll


def guarded_marginal_logprob(log_p_canonical, sampled_noncanonical_log_weights, m):
    if not sampled_noncanonical_log_weights:
        return log_p_canonical
    finite = [w for w in sampled_noncanonical_log_weights if math.isfinite(w)]
    if not finite:
        return log_p_canonical
    hi = max(finite)
    tail = hi + math.log(sum(math.exp(w - hi) for w in finite)) - math.log(m)
    return float(np.logaddexp(log_p_canonical, tail))


def doremi_step(alpha, excess_losses, eta=0.5, eps=1e-3):
    scaled = alpha * np.exp(eta * excess_losses)
    scaled = scaled / scaled.sum()
    k = len(alpha)
    return (1.0 - eps) * scaled + eps / k


def newton_schulz_polar(mat, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = mat / (mat.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x


def rmsnorm_jacobian_norm(x, eps=1e-8):
    x = x.clone().detach().requires_grad_(True)
    rms = torch.sqrt(x.pow(2).mean() + eps)
    y = x / rms
    j = torch.autograd.functional.jacobian(
        lambda v: v / torch.sqrt(v.pow(2).mean() + eps), x
    )
    return float(j.detach().norm()), float(y.detach().norm())


def affine_scan_gla(gates, updates):
    # Sequential recurrence S_t = G_t * S_{t-1} + U_t vs associative binary combine
    seq = []
    state = torch.zeros_like(updates[0])
    for g, u in zip(gates, updates):
        state = g * state + u
        seq.append(state)

    def combine(left, right):
        g_l, u_l = left
        g_r, u_r = right
        return g_r * g_l, g_r * u_l + u_r

    items = list(zip(gates, updates))
    prefix = [items[0]]
    for item in items[1:]:
        prefix.append(combine(prefix[-1], item))
    for s_ref, (_, s_scan) in zip(seq, prefix):
        torch.testing.assert_close(s_ref, s_scan, rtol=1e-5, atol=1e-6)
    return seq[-1]


def moe_load_balance_loss(probs_per_worker, top1_per_worker):
    # Compare worker-local vs global-batch load-balancing auxiliary loss E * sum(f_i * P_i)
    n_workers, batch, n_experts = probs_per_worker.shape
    local_losses = []
    for w in range(n_workers):
        p_mean = probs_per_worker[w].mean(dim=0)
        f = torch.bincount(top1_per_worker[w], minlength=n_experts).float() / batch
        local_losses.append(n_experts * float((f * p_mean).sum()))
    p_global = probs_per_worker.reshape(-1, n_experts).mean(dim=0)
    f_global = torch.bincount(top1_per_worker.reshape(-1), minlength=n_experts).float() / (
        n_workers * batch
    )
    global_loss = n_experts * float((f_global * p_global).sum())
    return float(np.mean(local_losses)), global_loss


def speculative_exact_distribution(p, q):
    accept = np.minimum(1.0, p / q)
    direct = q * accept
    mass_reject = 1.0 - direct.sum()
    residual = np.maximum(0.0, p - q)
    resampled = mass_reject * (residual / residual.sum()) if mass_reject > 1e-12 else 0.0
    return direct + resampled


def tp_rng_seed_rank_probe(d=32, tp=4, identical_seed=True):
    shards = []
    for r in range(tp):
        gen = torch.Generator().manual_seed(1234 if identical_seed else 1234 + r)
        shards.append(torch.randn(d, d // tp, generator=gen))
    full = torch.cat(shards, dim=1)
    return int(torch.linalg.matrix_rank(full))


def grpo_token_loss_comparison():
    # Two wrong rollouts with identical reward -1, lengths 10 and 100
    adv = -1.0
    seq_mean_per_tok_short = adv / (2 * 10)
    seq_mean_per_tok_long = adv / (2 * 100)
    dapo_tok_norm = adv / (10 + 100)
    return seq_mean_per_tok_short, seq_mean_per_tok_long, dapo_tok_norm


def moe_routed_rms_contraction(k=8, d=256, n_samples=2000):
    gen = torch.Generator().manual_seed(42)
    experts = torch.randn(n_samples, k, d, generator=gen)
    experts = experts / experts.pow(2).mean(dim=-1, keepdim=True).sqrt()
    flat_weights = torch.full((n_samples, k, 1), 1.0 / k)
    combined = (flat_weights * experts).sum(dim=1)
    unscaled_rms = float(combined.pow(2).mean().sqrt())
    rescaled_rms = float((math.sqrt(k) * combined).pow(2).mean().sqrt())
    return unscaled_rms, rescaled_rms


def moe_bf16_router_shift_flips(n_tokens=256, n_experts=64, k=8, shift=64.0):
    gen = torch.Generator().manual_seed(99)
    logits = 0.05 * torch.randn(n_tokens, n_experts, generator=gen, dtype=torch.float32)
    ref_sets = [set(row.tolist()) for row in logits.topk(k, dim=-1).indices]
    fp32_shifted = [set(row.tolist()) for row in (logits + shift).topk(k, dim=-1).indices]
    bf16_shifted = [
        set(row.tolist())
        for row in (logits + shift).to(torch.bfloat16).topk(k, dim=-1).indices
    ]
    fp32_flips = sum(a != b for a, b in zip(ref_sets, fp32_shifted)) / n_tokens
    bf16_flips = sum(a != b for a, b in zip(ref_sets, bf16_shifted)) / n_tokens
    return fp32_flips, bf16_flips


def moe_flat_aux_loss_mirage(n_tokens=64, n_experts=16):
    # Uniform router probabilities P_e = 1/E hide complete collapse onto expert 0 in aux_loss,
    # whereas MaxVio = max(c)/mean(c) - 1 exposes the (E - 1) overload immediately.
    probs = torch.full((n_tokens, n_experts), 1.0 / n_experts)
    counts = torch.zeros(n_experts)
    counts[0] = float(n_tokens)
    f = counts / n_tokens
    p_mean = probs.mean(dim=0)
    aux_loss = float(n_experts * (f * p_mean).sum())
    max_vio = float(counts.max() / counts.mean() - 1.0)
    return aux_loss, max_vio


def moe_quantile_vs_sign_balance(n_tokens=512, n_experts=16, k=2):
    # Solve per-expert bias directly from the target column quota vs one fixed 1e-3 sign step.
    gen = torch.Generator().manual_seed(123)
    base_skew = torch.linspace(1.5, -1.5, n_experts)
    scores = torch.sigmoid(0.2 * torch.randn(n_tokens, n_experts, generator=gen) + base_skew)

    def max_vio_with_bias(bias):
        idx = (scores + bias).topk(k, dim=-1).indices.reshape(-1)
        c = torch.bincount(idx, minlength=n_experts).float()
        return float(c.max() / c.mean() - 1.0), c

    mv0, c0 = max_vio_with_bias(torch.zeros(n_experts))
    sign_bias = 1e-3 * torch.sign(c0.mean() - c0)
    mv_sign, _ = max_vio_with_bias(sign_bias)

    # Damped leave-one-out quantile centering over 10 passes on the batch histogram
    q_bias = torch.zeros(n_experts)
    target = (n_tokens * k) // n_experts
    for _ in range(10):
        shifted = scores + q_bias
        top_vals, top_idx = shifted.topk(k + 1, dim=-1)
        in_topk = torch.zeros_like(shifted, dtype=torch.bool)
        in_topk.scatter_(1, top_idx[:, :k], True)
        loo_thresh = torch.where(
            in_topk, top_vals[:, k : k + 1], top_vals[:, k - 1 : k]
        )
        req_bias, _ = (loo_thresh - scores).sort(dim=0)
        b_star = 0.5 * (req_bias[target - 1] + req_bias[target])
        b_star = b_star - b_star.mean()
        q_bias = 0.5 * q_bias + 0.5 * b_star
    mv_quant, _ = max_vio_with_bias(q_bias)
    return mv0, mv_sign, mv_quant


def looped_survival_exit_and_collapse(losses=(2.40, 2.65, 2.65, 2.65), steps=400):
    # Survival exit distribution p_t = lambda_t * prod_{s<t}(1 - lambda_s) sums to 1,
    # -beta * H(p) == beta * KL(p || U) - beta * log(R), and converges to Gibbs exp(-L_t / beta).
    r = len(losses)
    loss_vec = torch.tensor(losses, dtype=torch.float64)

    def survival_probs(logits):
        lam = torch.sigmoid(logits)
        rem = torch.ones(1, dtype=logits.dtype)
        ps = []
        for t in range(r - 1):
            ps.append(rem * lam[t])
            rem = rem * (1.0 - lam[t])
        ps.append(rem)
        return torch.cat(ps)

    test_p = survival_probs(torch.tensor([0.3, -0.4, 0.8], dtype=torch.float64))
    ent = -(test_p * test_p.log()).sum()
    kl_u = (test_p * (test_p * r).log()).sum()
    assert abs(float(test_p.sum()) - 1.0) < 1e-12
    assert abs(float(-ent - (kl_u - math.log(r)))) < 1e-12

    final_p0 = {}
    for beta in (0.05, 0.15):
        g_logits = torch.zeros(r - 1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([g_logits], lr=1.0, max_iter=60)

        def closure():
            opt.zero_grad()
            p = survival_probs(g_logits)
            obj = (p * loss_vec).sum() + beta * (p * p.clamp_min(1e-15).log()).sum()
            obj.backward()
            return obj

        opt.step(closure)
        p_opt = survival_probs(g_logits.detach())
        gibbs = torch.softmax(-loss_vec / beta, dim=0)
        assert float((p_opt - gibbs).abs().max()) < 1e-5
        final_p0[beta] = float(p_opt[0])

    eps = 0.05
    collapsed_p = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    smooth_weights = (1.0 - eps) * collapsed_p + eps / 3.0
    return final_p0[0.05], final_p0[0.15], float(smooth_weights.min())


def margin_ratio_replay_selector():
    # Prioritise active errors (m_curr < 0) first, then correct items with smallest m_curr / m_parent.
    parent_margins = [3.0, 4.0, 2.5, 3.5]
    curr_logits = [
        [3.8, 1.1, 0.2],  # y=0: m_curr = +2.7, ratio = 0.90 (stable correct)
        [1.4, 1.2, 0.1],  # y=0: m_curr = +0.2, ratio = 0.05 (weakening correct)
        [0.9, 1.5, 0.3],  # y=0: m_curr = -0.6 (active error)
        [2.0, 1.3, 0.4],  # y=0: m_curr = +0.7, ratio = 0.20 (moderately weakened)
    ]
    errors, correct = [], []
    for idx, (m_par, row) in enumerate(zip(parent_margins, curr_logits)):
        m_cur = row[0] - max(row[1:])
        if m_cur < 0.0:
            errors.append((m_cur, idx))
        else:
            correct.append((m_cur / m_par, m_cur, idx))
    errors.sort()
    correct.sort()
    ordered = [i for _, i in errors] + [i for _, _, i in correct]
    return ordered


def run_all():
    torch.set_num_threads(1)
    merges = [((97,), (98,)), ((97, 98), (99,)), ((99,), (97,))]
    sample = b"abcabca"
    assert rank_bpe_encode(sample, merges) == replay_bpe_encode(sample, merges)

    corpus = ["aba", "ab", "ba"]
    probs = {"a": 0.4, "b": 0.4, "ab": 0.1, "ba": 0.1}
    p1, nll0 = unigram_em_step(corpus, probs)
    _, nll1 = unigram_em_step(corpus, p1)
    assert abs(sum(p1.values()) - 1.0) < 1e-12 and nll1 <= nll0 + 1e-12

    val = guarded_marginal_logprob(-0.02, [-math.inf, -math.inf, -math.inf], 3)
    assert math.isfinite(val) and abs(val - (-0.02)) < 1e-12

    w_dom = doremi_step(np.array([0.5, 0.5]), np.array([0.8, 0.1]))
    assert w_dom[0] > w_dom[1] and abs(w_dom.sum() - 1.0) < 1e-12

    torch.manual_seed(7)
    m = torch.randn(8, 8)
    u, _, vt = torch.linalg.svd(m)
    polar = u @ vt
    ns = newton_schulz_polar(m, steps=6)
    svals = torch.linalg.svdvals(ns)
    assert float((svals - 1.0).abs().max()) < 0.35 and float(torch.trace(polar.T @ ns)) > 5.0

    j_unit, _ = rmsnorm_jacobian_norm(torch.ones(16))
    j_decayed, _ = rmsnorm_jacobian_norm(0.1 * torch.ones(16))
    assert abs(j_decayed / j_unit - 10.0) < 1e-4

    gates = [torch.sigmoid(torch.randn(4, 4)) for _ in range(6)]
    updates = [torch.randn(4, 4) for _ in range(6)]
    affine_scan_gla(gates, updates)

    # Worker 0 sees pure code (routes to expert 0); Worker 1 sees pure prose (routes to expert 1)
    probs_w = torch.tensor(
        [[[0.9, 0.1]] * 8, [[0.1, 0.9]] * 8], dtype=torch.float32
    )
    top1_w = torch.tensor([[0] * 8, [1] * 8], dtype=torch.long)
    local_lb, global_lb = moe_load_balance_loss(probs_w, top1_w)
    assert local_lb > 1.75 and abs(global_lb - 1.0) < 1e-6

    p = np.array([0.55, 0.25, 0.15, 0.05])
    q = np.array([0.20, 0.45, 0.25, 0.10])
    out = speculative_exact_distribution(p, q)
    np.testing.assert_allclose(out, p, atol=1e-12)

    assert tp_rng_seed_rank_probe(32, 4, identical_seed=True) == 8
    assert tp_rng_seed_rank_probe(32, 4, identical_seed=False) == 32

    s_short, s_long, s_dapo = grpo_token_loss_comparison()
    assert abs(s_short) == 10.0 * abs(s_long) and s_dapo < 0

    rms_raw, rms_scaled = moe_routed_rms_contraction(k=8)
    assert abs(rms_raw - 1.0 / math.sqrt(8)) < 0.015 and abs(rms_scaled - 1.0) < 0.04

    fp32_flips, bf16_flips = moe_bf16_router_shift_flips()
    assert fp32_flips == 0.0 and bf16_flips > 0.5

    aux_mirage, mv_mirage = moe_flat_aux_loss_mirage(n_tokens=64, n_experts=16)
    assert abs(aux_mirage - 1.0) < 1e-6 and abs(mv_mirage - 15.0) < 1e-6

    mv0, mv_sign, mv_quant = moe_quantile_vs_sign_balance()
    assert mv_sign > 3.0 and mv_quant < 0.25 and mv_quant < mv0

    p0_low_beta, p0_high_beta, min_smooth_w = looped_survival_exit_and_collapse()
    assert p0_low_beta > 0.98 and p0_high_beta < 0.65 and abs(min_smooth_w - 0.05 / 3.0) < 1e-12
    assert margin_ratio_replay_selector() == [2, 1, 3, 0]

    print(
        "frontier_checks:",
        "unigram_nll", round(nll0, 4), "->", round(nll1, 4),
        "rmsnorm_jac_ratio", round(j_decayed / j_unit, 2),
        "moe_lb_local_vs_global", (round(local_lb, 3), round(global_lb, 3)),
        "moe_rms", (round(rms_raw, 3), round(rms_scaled, 3)),
        "bf16_flips", round(bf16_flips, 3),
        "quantile_maxvio", (round(mv_sign, 2), round(mv_quant, 3)),
        "loop_p0", (round(p0_low_beta, 3), round(p0_high_beta, 3)),
        "tp_rank_bug_vs_fixed", (8, 32),
    )


if __name__ == "__main__":
    run_all()
