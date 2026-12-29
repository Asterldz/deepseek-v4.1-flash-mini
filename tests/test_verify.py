from dataclasses import replace
import torch
from v41_mini import ModelConfig
from v41_mini.experts import MoE
from v41_mini.inspect import parameter_ledger
from v41_mini.verify import _reference_dense_moe, format_markdown, run_verification


def test_sparse_eval_moe_matches_dense_loop_bit_exactly():
    torch.manual_seed(17)
    c = replace(ModelConfig.compact(), dim=32, expert_dim=16)
    moe = MoE(c).eval()
    for seq_len in (1, 5):
        x = torch.randn(2, seq_len, c.dim)
        with torch.no_grad():
            actual, balance, counts = moe(x)
            expected = _reference_dense_moe(moe, x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.isfinite(balance)
        assert int(counts.sum().item()) == 2 * seq_len * c.topk_experts


def test_parameter_ledger_covers_all_shipping_configs():
    expected_totals = {
        'configs/v41_text_mini_500m.json': (501_539_072, 102_514_368),
    }
    for path in ('configs/v41_text_mini_172m.json', 'configs/v41_text_mini_500m.json', 'configs/v41_text_mini.proposal.json'):
        c = ModelConfig.from_json(path)
        ledger = parameter_ledger(c)
        assert ledger['total_parameters'] > ledger['active_matrix_proxy_excluding_lookup_tables'] > 0
        assert sum(ledger['optimizer_parameter_groups'].values()) == ledger['total_parameters']
        assert sum(ledger['layer_modes'].values()) == c.layers
        if path in expected_totals:
            total, active = expected_totals[path]
            assert ledger['total_parameters'] == total
            assert ledger['active_matrix_proxy_excluding_lookup_tables'] == active


def test_verification_report_passes_all_invariants():
    report = run_verification()
    checks = report['checks']
    assert len(report['specs']) == 3
    assert checks['causal_perturbation_max_abs_diff'] <= 2e-5
    assert checks['prefill_decode_max_abs_diff'] <= 2e-5
    assert checks['hierarchical_prefill_decode_max_abs_diff'] <= 2e-5
    assert checks['bounded_replay_decoder_skip_ratio'] > 0.5
    assert checks['mhc_sinkhorn_row_max_err'] < 2e-4
    assert checks['mhc_sinkhorn_col_max_err'] < 2e-5
    assert checks['router_bias_dtype_after_bf16'] == 'torch.float32'
    assert checks['router_bias_bf16_conversion_err'] == 0.0
    assert checks['router_bias_sub_ulp_step_err'] < 1e-6
    assert checks['moe_sparse_eval_vs_dense_max_abs_diff'] == 0.0
    md = format_markdown(report)
    assert '501,539,072' in md and '102,514,368' in md
