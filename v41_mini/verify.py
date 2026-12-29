"""Reproducible architecture, numerical fidelity, and inference equivalence audit."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import torch
from .config import ModelConfig
from .experts import MoE
from .inspect import parameter_ledger
from .model import TextMini


DEFAULT_CONFIGS = (
    'configs/v41_text_mini_172m.json',
    'configs/v41_text_mini_500m.json',
    'configs/v41_text_mini.proposal.json',
)


def _reference_dense_moe(moe: MoE, x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    scores = torch.nn.functional.softplus(torch.nn.functional.linear(flat.float(), moe.router.weight.float())).sqrt()
    indices = (scores + moe.routing_bias).topk(moe.topk, -1).indices
    weights = scores.gather(-1, indices)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20) * moe.route_scale
    out = moe.shared(flat).float()
    for e, expert in enumerate(moe.experts):
        rows, slots = torch.where(indices == e)
        y = expert(flat[rows]).float() * weights[rows, slots, None]
        out = out.index_add(0, rows, y)
    return out.reshape(shape).to(x.dtype)


def run_verification(config_paths=DEFAULT_CONFIGS, seed=42):
    torch.manual_seed(seed)
    specs = []
    for path in config_paths:
        if Path(path).exists():
            c = ModelConfig.from_json(path)
            ledger = parameter_ledger(c)
            specs.append(dict(
                config=path,
                name=ledger['name'],
                layers=f"{c.encoder_layers}+{c.layers - c.encoder_layers}",
                dim=c.dim,
                experts=f"{c.routed_experts}+1 (top-{c.topk_experts})",
                total_parameters=ledger['total_parameters'],
                active_parameters=ledger['active_matrix_proxy_excluding_lookup_tables'],
                active_ratio=ledger['active_ratio'],
                engram_table_parameters=ledger['engram_table_parameters'],
                dspark_parameters=ledger['dspark_parameters'],
                layer_modes=ledger['layer_modes'],
                optimizer_parameter_groups=ledger['optimizer_parameter_groups'],
            ))

    # 1. Causality, prefill/decode equivalence (standard & hierarchical), and bounded_replay skip check
    tiny = ModelConfig.tiny(layers=24)
    model = TextMini(tiny).eval()
    ids = torch.randint(0, tiny.vocab_size, (1, 21))
    with torch.no_grad():
        full = model(ids).logits
        perturbed = ids.clone()
        perturbed[:, 11:] = (perturbed[:, 11:] + 13) % tiny.vocab_size
        causal_diff = float((full[:, :11] - model(perturbed).logits[:, :11]).abs().max())

        logits, state = model.prefill(ids[:, :7])
        decode_diffs = [float((logits - full[:, 6]).abs().max())]
        for i in range(7, ids.shape[1]):
            logits, state = model.decode(ids[:, i:i + 1], state)
            decode_diffs.append(float((logits - full[:, i]).abs().max()))

        hier_model = TextMini(replace(tiny, hierarchical_index=True)).eval()
        hier_model.load_state_dict(model.state_dict())
        h_full = hier_model(ids).logits
        h_logits, h_state = hier_model.prefill(ids[:, :7])
        hier_diffs = [float((h_logits - h_full[:, 6]).abs().max())]
        for i in range(7, ids.shape[1]):
            h_logits, h_state = hier_model.decode(ids[:, i:i + 1], h_state)
            hier_diffs.append(float((h_logits - h_full[:, i]).abs().max()))

        long_ids = torch.randint(0, tiny.vocab_size, (1, 24))
        _, replay_state = model.prefill(long_ids, mode='bounded_replay')
        enc_tokens = replay_state.layer_tokens[0]
        dec_tokens = replay_state.layer_tokens[tiny.encoder_layers]

    # 2. mHC 20-step Sinkhorn doubly-stochastic residual check
    with torch.no_grad():
        _, _, comb = model.blocks[0].hc_attn(torch.randn(1, 8, tiny.hc_streams, tiny.dim))
        mhc_row_err = float((comb.sum(-1) - 1.0).abs().max())
        mhc_col_err = float((comb.sum(-2) - 1.0).abs().max())

    # 3. BF16 routing_bias sub-ULP preservation
    moe_probe = MoE(replace(ModelConfig.compact(), dim=32, expert_dim=16)).eval()
    with torch.no_grad():
        moe_probe.routing_bias.fill_(1.0001)
        before = moe_probe.routing_bias.clone()
        moe_probe.bfloat16()
        bias_dtype = str(moe_probe.routing_bias.dtype)
        bias_conv_err = float((moe_probe.routing_bias - before).abs().max())
        counts = torch.arange(moe_probe.routing_bias.numel(), dtype=torch.float32)
        moe_probe.update_bias(counts, 0.001)
        expected = before + 0.001 * torch.sign(counts.mean() - counts)
        expected -= expected.mean()
        bias_step_err = float((moe_probe.routing_bias - expected).abs().max())

    # 4. Sparse-eval MoE bit-exact equivalence & single-token decode latency ratio (32+1 top-4)
    moe_bench = MoE(replace(ModelConfig.compact(), dim=128, expert_dim=64)).eval()
    x_tok = torch.randn(1, 1, 128)
    with torch.no_grad():
        sparse_out, _, _ = moe_bench(x_tok)
        dense_out = _reference_dense_moe(moe_bench, x_tok)
        moe_eval_diff = float((sparse_out - dense_out).abs().max())
        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            _reference_dense_moe(moe_bench, x_tok)
        dense_ms = (time.perf_counter() - t0) * 1000 / iters
        t0 = time.perf_counter()
        for _ in range(iters):
            moe_bench(x_tok)
        sparse_ms = (time.perf_counter() - t0) * 1000 / iters

    return dict(
        specs=specs,
        checks=dict(
            causal_perturbation_max_abs_diff=causal_diff,
            prefill_decode_max_abs_diff=max(decode_diffs),
            hierarchical_prefill_decode_max_abs_diff=max(hier_diffs),
            bounded_replay_encoder_tokens=enc_tokens,
            bounded_replay_decoder_tokens=dec_tokens,
            bounded_replay_decoder_skip_ratio=round(1.0 - dec_tokens / enc_tokens, 4),
            mhc_sinkhorn_row_max_err=mhc_row_err,
            mhc_sinkhorn_col_max_err=mhc_col_err,
            router_bias_dtype_after_bf16=bias_dtype,
            router_bias_bf16_conversion_err=bias_conv_err,
            router_bias_sub_ulp_step_err=bias_step_err,
            moe_sparse_eval_vs_dense_max_abs_diff=moe_eval_diff,
            moe_single_token_dense_ms=round(dense_ms, 3),
            moe_single_token_sparse_ms=round(sparse_ms, 3),
            moe_single_token_speedup=round(dense_ms / max(sparse_ms, 1e-6), 2),
        ),
    )


def format_markdown(report):
    lines = ['### Parameter & Active-Matrix Ledger', '',
             '| Config | Layers (CED) | Dim | Experts | Total Params | Active Matrix Params | Active % | Engram Tables | DSpark |',
             '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for s in report['specs']:
        lines.append(
            f"| `{Path(s['config']).name}` | {s['layers']} | {s['dim']} | {s['experts']} "
            f"| {s['total_parameters']:,} | {s['active_parameters']:,} | {s['active_ratio']*100:.1f}% "
            f"| {s['engram_table_parameters']:,} | {s['dspark_parameters']:,} |"
        )
    c = report['checks']
    lines += [
        '', '### Numerical & Architectural Verification', '',
        '| Verification Check | Result |',
        '| --- | --- |',
        f"| Future-token causality `max_abs_diff` | `{c['causal_perturbation_max_abs_diff']:.2e}` |",
        f"| Prefill + Decode vs full forward `max_abs_diff` | `{c['prefill_decode_max_abs_diff']:.2e}` |",
        f"| Hierarchical-index Prefill + Decode `max_abs_diff` | `{c['hierarchical_prefill_decode_max_abs_diff']:.2e}` |",
        f"| `bounded_replay` decoder tokens skipped (`seq=24, window=8`) | `{c['bounded_replay_decoder_skip_ratio']*100:.1f}%` (`{c['bounded_replay_decoder_tokens']}/{c['bounded_replay_encoder_tokens']}`) |",
        f"| mHC 20-step Sinkhorn row / col max residual | `{c['mhc_sinkhorn_row_max_err']:.2e}` / `{c['mhc_sinkhorn_col_max_err']:.2e}` |",
        f"| `routing_bias` after `.bfloat16()` (dtype / conv err / 0.001 step err) | `{c['router_bias_dtype_after_bf16']}` / `{c['router_bias_bf16_conversion_err']:.1e}` / `{c['router_bias_sub_ulp_step_err']:.1e}` |",
        f"| Sparse-eval MoE vs dense loop `max_abs_diff` (32+1 top-4) | `{c['moe_sparse_eval_vs_dense_max_abs_diff']:.1e}` (`{c['moe_single_token_speedup']}x` faster 1-token CPU) |",
    ]
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--markdown', action='store_true', help='Print a Markdown summary instead of JSON')
    args = p.parse_args()
    report = run_verification()
    print(format_markdown(report) if args.markdown else json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
