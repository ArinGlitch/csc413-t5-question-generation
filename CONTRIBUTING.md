# Team workflow

Use one branch per change, open a pull request, and ask a teammate to review before merging.
Keep downloaded data, model weights, local checkpoints, and credentials out of Git.
Publish optional weights as GitHub Release assets. Small inference configs and
tokenizers may be tracked alongside run records. Keep ordinary generated outputs local.
Commit the reviewed test predictions under `reports/` as evaluation evidence, along
with result summaries, figures, and selected qualitative examples.

Run `PYTHONPATH=src python -m unittest discover -s tests -v` before submitting a change.
For each real experiment, save the config, dependency lock (`pip freeze`), split manifest,
training logs, metrics and hardware/runtime notes. Use validation for tuning and freeze
settings before generating test results. Both modes must share splits and decoding settings.

## Invitations

Owner: Settings → Collaborators → Add people. Invite John, Andy, and Urja by their confirmed
GitHub usernames, and grant write access. Each person must accept their invitation.
CLI equivalent (replace USERNAME with a confirmed username):

```bash
gh api --method PUT repos/ArinGlitch/csc413-t5-question-generation/collaborators/USERNAME -f permission=push
```

This repository is public, so instructors can read it without an invitation. The course
December 1, 2026 email deadline applies only if the repository becomes private.
Final report and `github.txt` are due **December 8, 2026** according to the provided course handout.
