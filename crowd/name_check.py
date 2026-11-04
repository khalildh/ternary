"""New-name checks for the LLM crowd coordinator (crowd/llm.py --name-check MODULE:FUNC; docs/crowd_training.md
"Containing cheaters"). A name is free, so a cheater banned at its first bad result comes back under a new one; a check
on a name's first job request is what makes a name cost something.

The hook: FUNC(name, address, token) -> None to let the name in, or the reason it is refused (shown to the worker).
`token` is the job request's `token=` parameter (crowd/static/llm_core.js passes opts.token; the page reads it from its
`?token=` or the token box). A CAPTCHA or proof-of-work service plugs in here: a Cloudflare Turnstile check would POST
the token with the site's secret to Turnstile's siteverify endpoint and return None when it says success; an ALTCHA
check would verify the solved challenge's HMAC. Neither is set up here (no third-party account); two checks that need
none:

    allow           every name (the default)
    signed_names    names with an invite token: HMAC-SHA256(CROWD_NAME_SECRET, name), hex, which the operator hands
                    out (`CROWD_NAME_SECRET=... python -m crowd.name_check NAME` prints a name's token)

Python: the coordinator's HTTP side.
"""

import hashlib
import hmac
import os
import sys


def allow(name, address, token):
    return None


def name_token(name, secret=None):
    secret = secret if secret is not None else os.environ.get("CROWD_NAME_SECRET", "")
    return hmac.new(secret.encode(), name.encode(), hashlib.sha256).hexdigest()


def signed_names(name, address, token):
    if not os.environ.get("CROWD_NAME_SECRET"):
        return "the coordinator has no CROWD_NAME_SECRET: no names can be checked"
    if not hmac.compare_digest(token, name_token(name)):
        return "this name needs an invite token (token=...)"
    return None


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(n, name_token(n))
