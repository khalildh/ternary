"""Read-only campaign dashboard projection from durable round receipts.

The optional module entrypoint overlays only the dashboard on a frozen campaign
server. It lets existing pinned campaigns retain their original execution code.
"""
from scripts.webgpu_train.campaign_round import read


def round_result(directory):
    receipt = read(directory / 'receipt.json')
    snapshot_path = directory / 'device-status.json'
    snapshot = read(snapshot_path) if snapshot_path.exists() else {}
    verified = receipt.get('verified') is True
    # An unguarded outcome is diagnostic data, never a completed quality result.
    outcome = ((receipt.get('result') or {}).get('outcome') or {}) if verified else {}
    evaluation = outcome.get('evaluation') or {}
    scores = evaluation.get('scores') or {}
    families = []
    for name in sorted(set(scores.get('base', {})) & set(scores.get('candidate', {}))):
        before, after = scores['base'][name], scores['candidate'][name]
        if before['tokens'] <= 0 or before['tokens'] != after['tokens']:
            continue
        families.append(dict(name=name, tokens=before['tokens'],
            base_loss=before['loss_sum_q16'] / 65536 / before['tokens'],
            candidate_loss=after['loss_sum_q16'] / 65536 / after['tokens'],
            regressed=name in evaluation.get('regressed_families', [])))
    workers = {name: dict(w) for name, w in snapshot.get('workers', {}).items()}
    for name, worker in workers.items():
        worker.update(stage='verified' if verified else 'interrupted', native_replay_verified=verified)
    for shard in outcome.get('shard_receipts', []):
        worker = workers.setdefault(shard['worker'], {})
        worker.update(native_replay_verified=shard.get('native_replay_verified') is True,
                      replay_file_count=len(shard['replay_files']) if 'replay_files' in shard else None)
    return dict(attempt=directory.name, attempt_index=receipt.get('next_state', {}).get('attempts', 0),
        round=receipt['request']['round'], verified=verified,
        promoted=outcome.get('promoted') is True if verified else None,
        workers=workers, traffic=snapshot.get('traffic'), families=families,
        macro_base_loss=sum(f['base_loss'] for f in families)/len(families) if families else None,
        macro_candidate_loss=sum(f['candidate_loss'] for f in families)/len(families) if families else None,
        macro_gain_passed=evaluation.get('macro_gain_passed'),
        regressed_families=evaluation.get('regressed_families', []),
        active_package_id=outcome.get('active_package_id'),
        candidate_package_id=evaluation.get('candidate_package_id'))


def dashboard_status(campaign):
    # finish() commits a receipt before moving the cursor. Exclude that same
    # attempt from current work even in this brief transition.
    with campaign.lock:
        summary, active = dict(campaign.public), campaign.journal.get('active')
    directories = sorted((campaign.state / 'receipts').iterdir(), key=lambda p: p.name)
    history = [round_result(p) for p in directories if (p / 'receipt.json').exists()]
    history.sort(key=lambda r: (r['round'], r['attempt_index'], r['attempt']))
    current = dict(workers={}, jobs=[], events=[], shards_submitted=0,
                   traffic=dict(state_full=0, state_delta=0, data=0, base=0, upload=0))
    if active and not (campaign.state / 'receipts' / active / 'receipt.json').exists():
        path = campaign.state / 'attempts' / active / 'device-status.json'
        if path.exists():
            try:
                current = read(path)
            except FileNotFoundError:
                pass  # finish() moved the attempt; the next poll sees its receipt.
    return dict(current, phase=summary['phase'], round=summary['round'], rounds='ongoing',
        done=False, merging=summary['phase'] == 'verifying', mode='full', settings={}, history=[],
        round_history=history, protected_agent=True, shared=campaign.config.get('workers_per_round', 1) == 2,
        contributors_required=campaign.config.get('workers_per_round', 1), package_id=summary['package_id'],
        training_url=training_url(campaign.config, summary['package_id']))


def training_url(config, package_id):
    from scripts.webgpu_train.campaign_server import training_url as url
    return url(config, package_id)


def main():
    from scripts.webgpu_train import campaign_server

    class DashboardCampaign(campaign_server.Campaign):
        dashboard_status = dashboard_status

    # Compatibility entrypoint for already-pinned servers; training, receipt
    # creation, replay and gate code are all inherited without modification.
    campaign_server.Campaign = DashboardCampaign
    campaign_server.main()


if __name__ == '__main__':
    main()
