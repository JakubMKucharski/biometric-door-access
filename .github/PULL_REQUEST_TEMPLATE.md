## What does this PR do?

## Related issue

Closes #

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Documentation
- [ ] Refactoring (no functional change)

## Checklist

- [ ] No secrets, credentials, IPs, MACs or personal data in the diff (including test blocks and docstrings)
- [ ] All tunable values go through `config.yaml` / `config_switchbot.yaml`, not hardcoded
- [ ] `python3 -m py_compile` passes on all touched Python files
- [ ] Module `__main__` self-tests still pass (e.g. `lock_crypto.py`)
- [ ] No disk I/O or locks added to the real-time inference path
- [ ] Documentation updated where behavior changed

## How was this tested?

Describe your hardware and manual test procedure (or state that you could not test on hardware).
