import argparse
import json
import torch
from .dspark import DSpark
from .model import TextMini
from .optim import parameter_groups
from .train import load_config


def parameter_ledger(config):
    """Compute exact parameter and per-token active-parameter counts using meta tensors."""
    with torch.device('meta'):
        model = TextMini(config)
        draft = DSpark(config)
    total = sum(p.numel() for p in model.parameters())
    embed = sum(p.numel() for p in model.embed.parameters())
    head = sum(p.numel() for p in model.head.parameters())
    final_norm = sum(p.numel() for p in model.norm.parameters())
    engram_tables = sum(
        sum(p.numel() for p in b.engram.table.parameters())
        for b in model.blocks if b.engram is not None
    )
    inactive_routed = sum(
        (config.routed_experts - config.topk_experts) * sum(p.numel() for p in b.moe.experts[0].parameters())
        for b in model.blocks
    )
    active_excluding_lookups = total - embed - engram_tables - inactive_routed

    optimizer_breakdown = {'muon': 0, 'sinkhorn': 0, 'adamw': 0}
    for group in parameter_groups(model, lr=1e-3, optimizer='hybrid'):
        optimizer_breakdown[group['kind']] += sum(p.numel() for p in group['params'])

    layers = []
    mode_counts = {'SWA': 0, 'Full': 0, 'Reindex': 0, 'Reuse': 0}
    for i, b in enumerate(model.blocks):
        mode = (
            'SWA' if config.compress_ratios[i] == 0
            else 'Full' if i in config.kv_sources
            else 'Reindex' if i in config.index_sources
            else 'Reuse'
        )
        mode_counts[mode] += 1
        layers.append(dict(
            layer=i,
            stage='encoder' if i < config.encoder_layers else 'decoder',
            mode=mode,
            dim=config.dim,
            experts=f'{config.routed_experts}+1',
            topk=config.topk_experts,
            parameters=sum(p.numel() for p in b.parameters()),
            engram=b.engram is not None,
        ))
    return dict(
        name=config.name,
        total_parameters=total,
        total_backbone_including_engram=total,
        active_matrix_proxy_excluding_lookup_tables=active_excluding_lookups,
        active_ratio=round(active_excluding_lookups / total, 4),
        engram_table_parameters=engram_tables,
        dspark_parameters=sum(p.numel() for p in draft.parameters()),
        non_block_parameters={'embedding': embed, 'head': head, 'final_norm': final_norm},
        layer_modes=mode_counts,
        optimizer_parameter_groups=optimizer_breakdown,
        layers=layers,
    )


def main():
    p = argparse.ArgumentParser(description='Verify real module shapes using meta tensors (no weight allocation)')
    p.add_argument('--config', default='configs/v41_text_mini_500m.json')
    args = p.parse_args()
    c = load_config(args.config)
    print(json.dumps(parameter_ledger(c), indent=2))


if __name__ == '__main__':
    main()
