# Reporting issues

Include the source commit, operating system, Python version, numerical library versions and a minimal synthetic reproducer. State the expected and observed decisions, including any unresolved candidates. Keep recordings, biometric data and model parameters out of reports. See [SECURITY.md](SECURITY.md) for sensitive reports.

Use `python -B scripts/check.py` and `python -B scripts/release_audit.py` before proposing changes. New distributed files require an explicit manifest update in the checker.
