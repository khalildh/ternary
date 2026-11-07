import json,sys
for f in sys.argv[1:]:
  for r in json.load(open(f)):
    print(f"== {r['tok']} seed{r['seed']} params={r['params']} (emb {r['emb_params']}, nonemb {r['nonemb_params']}) vocab={r['vocab']} steps={r['steps']} tokens_seen={r['train_tokens_seen']} best_val_step={r['best_val_step']} time={r['train_time_s']:.0f}s")
    for k,v in r['test'].items():
      for mode in ['greedy','constrained']:
        m=v[mode]; print(f"  {k:10s} {mode:11s} exact={m['exact']:.3f} host={m['host']:.3f} path={m['path']:.3f} wT={m['w_targets']} host_has_wx={m['pred_host_has_wx']} exact_w->wx={m['pred_host_is_exact_w_to_wx']}")
    print('  test_w greedy fails:', r['test']['test_w']['greedy_fail_examples'][:5])
    print('  test_ord fails:', r['test']['test_ord']['greedy_fail_examples'][:3])
