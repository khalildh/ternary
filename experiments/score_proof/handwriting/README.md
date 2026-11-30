# Replayable training round

A small pure-issuance research example. The displayed units are simulated. Dataset by E. Alpaydin and C. Kaynak (1998), UCI Optical Recognition of Handwritten Digits, https://doi.org/10.24432/C50P49 . Fetch its original archive into this folder. The program checks the archive's SHA-256.

    curl -fL 'https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip' -o optdigits.zip
    python -m pip install numpy cryptography
    python round_demo.py --verify 5e6f7869fb66d5769a800eca544d4fdabf7f529b557803abb89dc8a2d7a56ed2

The command replays the supplied transcript and returns the provider key, two baseline scores, candidate score and entitlement. Run python round_demo.py to rebuild the transcript and exercise the negative cases. Do this in a writable directory. A fresh rebuild replaces summary.json and transcript.json. All signing keys are public reproducibility fixtures.

The header stands in for an agreed, ordered history through the work set and pre-output reservation. The demo supports one epoch, one fixed training recipe and one payable job. It tests work eligibility, allocation, exact replay, a fail-closed reservation check even before the first payout, and global duplicate suppression within a local sequential ledger. Consensus, durable recovery, multiple-job frontier progression, private holdouts, and availability are outside this example. Deterministic replay checks the returned artifact, not physical authorship of computation. The well-known public test set demonstrates reproducibility, not economic value or leak resistance. No blockchain or token has been deployed.
