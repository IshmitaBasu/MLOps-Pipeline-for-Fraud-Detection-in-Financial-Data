"""Fail closed if the GitHub release environment lacks required reviewers."""
from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def has_required_reviewers(environment: object) -> bool:
    if not isinstance(environment, dict) or not isinstance(environment.get("protection_rules"), list):
        return False
    return any(
        isinstance(rule, dict)
        and rule.get("type") == "required_reviewers"
        and isinstance(rule.get("reviewers"), list)
        and bool(rule["reviewers"])
        for rule in environment["protection_rules"]
    )


def main() -> int:
    repository = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GH_TOKEN"]
    request = Request(
        f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{repository}/environments/research-release",
        headers={"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}",
                 "X-GitHub-Api-Version": "2022-11-28"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            environment = json.load(response)
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        print(f"Cannot verify release environment: {type(exc).__name__}.")
        return 1
    if not has_required_reviewers(environment):
        print("Release blocked: configure at least one required reviewer for research-release.")
        return 1
    print("Release environment has a required reviewer rule.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
