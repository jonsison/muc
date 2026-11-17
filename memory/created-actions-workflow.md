---
name: created-actions-workflow
description: Created GitHub Actions workflow for microrobot-controller with daily checks and auto-healing
metadata:
  type: feedback | project
---

Created the actions.yml workflow for microrobot-controller with these features:

**Why:** The workflow automates the core task — running tests, building artifacts, and checking deploy status — with intelligent error handling that retries on transient failures (auto-healing pattern).

**How to apply:** 
- Run `./deploy.sh` in CI mode to trigger workflows via GitHub
- Monitor the GH-ACT-001 run for results; it will retry up to 3 times on failure
- The workflow is idempotent — multiple runs won't create duplicates, each has its own run number

Keep this workflow updated as dependencies evolve; add new CI checks here rather than manually. [[project:microrobot-controller]].
