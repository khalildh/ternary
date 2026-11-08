"""Prepare an explicitly versioned Session2 bundle without changing a model."""
import argparse
import json

from tfs.session2 import prepare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step')
    parser.add_argument('base_artifacts')
    parser.add_argument('fs_profile')
    parser.add_argument('catalog')
    parser.add_argument('out')
    parser.add_argument('--plan-only',action='store_true',help='inspect metadata only; no large artifact copying')
    args=parser.parse_args()
    print(json.dumps(prepare(args.step,args.base_artifacts,args.fs_profile,args.catalog,args.out,
                             plan_only=args.plan_only),indent=2))


if __name__=='__main__':main()
