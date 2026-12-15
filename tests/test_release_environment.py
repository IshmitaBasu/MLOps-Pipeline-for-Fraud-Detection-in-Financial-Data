"""Release environment protection fails closed for absent or malformed rules."""
from tools.check_release_environment import has_required_reviewers


def test_requires_nonempty_reviewer_rule():
    assert has_required_reviewers({"protection_rules": [{"type": "required_reviewers", "reviewers": [{"type": "User"}]}]})
    for value in (None, {}, {"protection_rules": []}, {"protection_rules": [None]},
                  {"protection_rules": [{"type": "required_reviewers", "reviewers": []}]},
                  {"protection_rules": [{"type": "wait_timer", "reviewers": [{"type": "User"}]}]}):
        assert not has_required_reviewers(value)
