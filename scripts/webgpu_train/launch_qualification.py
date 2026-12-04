"""Compare a full cloud training round with its independently executed Mac run."""
import argparse
import json
from pathlib import Path

from scripts.webgpu_train.launch_tuning import run
from scripts.webgpu_train.campaign_judge import decide


def qualify(campaign, reference, output):
    campaign, output = Path(campaign), Path(output)
    reference = json.loads(Path(reference).read_text())
    config = json.loads((campaign / 'campaign.json').read_text())
    budget = config.get('examples_per_family')
    if (budget not in (4, 16) or config['workers_per_round'] != 2 or
            config['opts'] != 'etrit=1 mixed=0 lr=67109 attn=recompute attn_chunk=32 layer_recompute=1'):
        raise ValueError('cloud campaign differs from the selected launch configuration')
    output.mkdir(parents=True, exist_ok=False)
    candidate = run(campaign, output / 'candidate-run', {4:'long', 16:'extended'}[budget], offset=2*budget,
                    seed_index=2, evaluation='heldout')
    exact = candidate['shard_files'] == reference['shard_files']
    if not exact:
        raise ValueError('cloud training differs from the independent Mac shard files')
    baseline = run(campaign, output / 'base-run', 'base', evaluation='heldout')
    convert = lambda scores: {k:dict(loss_sum_q16=round(v['loss'] * 65536 * v['tokens']), tokens=v['tokens'])
                              for k,v in scores.items()}
    gate = decide(convert(baseline['scores']), convert(candidate['scores']),
                  json.loads((campaign / 'heldout/groups.json').read_text()))
    result = dict(exact_mac_shards=exact, files_per_shard=[len(s) for s in candidate['shard_files']],
        training=candidate['training'], gate=gate, base_scores=baseline['scores'],
        candidate_scores=candidate['scores'],
        scope='full native cloud/Mac training parity and frozen quality gate; no public model promotion')
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('campaign', 'reference', 'output'):
        parser.add_argument(name)
    qualify(**vars(parser.parse_args()))
