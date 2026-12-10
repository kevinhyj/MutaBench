## Summary
Describe the code change, new adapter, or leaderboard submission.

## Checklist
- [ ] `python -m pytest -q` passes
- [ ] `python scripts/verify_release.py` passes (historical frozen manifest untouched)
- [ ] `python scripts/audit_publication.py` passes (no secrets or large files)
- [ ] If submitting leaderboard results: `submissions/<org>/<file>.json` passes `mutabench pack-submission --verify-only`
