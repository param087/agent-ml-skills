# Contributing to agent-ml-skills

Thanks for helping make AI agents better at ML! Contributions of new skills, fixes, and improvements are all welcome.

## Ways to contribute

- **Add a new skill** for an ML / Data Science / MLOps workflow agents get wrong.
- **Improve an existing skill** — better patterns, clearer pitfalls, updated libraries.
- **Fix the installer or tooling.**
- **Report bugs or request skills** via [issues](https://github.com/param087/agent-ml-skills/issues).

## Anatomy of a skill

Each skill lives in `skills/<skill-name>/SKILL.md`, where `<skill-name>` is short and `kebab-case`. The file has two parts:

```markdown
---
name: time-series-forecasting
description: Use when forecasting a time-indexed target. Covers train/test splitting without leakage, baseline models, feature lags, and backtesting.
---

# Time-Series Forecasting

## Overview
One paragraph: what this is and the single most important idea.

## When to use
- Bullet trigger conditions.

## Workflow / patterns
Concrete, copy-pasteable code. Show the *right* way.

## Pitfalls
The mistakes agents actually make.

## Hand-off
What the agent should produce, and which skill comes next.
```

### Frontmatter rules (enforced by CI)

- `name` **must** match the directory name exactly.
- `description` **must** start with `Use when` and be **30–500 characters**.
- The `description` is the trigger the agent reads — make it specific about *when*, not *what*.

### Writing guidelines

- **Be concrete.** Prefer a 10-line code example over a paragraph of prose.
- **Be leakage-safe.** Any data transform must fit on training data only.
- **Always include a Pitfalls section.** This is the highest-value part.
- **Keep it focused.** One workflow per skill; hand off to others rather than sprawling.
- **No secrets, no proprietary code, no copy-pasted licensed text.**

## Local development

```bash
# Validate every skill (runs in CI)
node scripts/validate-skills.mjs

# See your skill in the catalog
node install.mjs list

# Try installing into a throwaway dir
node install.mjs install --dir /tmp/skills-test
```

Requires **Node >= 18**. There are no dependencies to install.

## Submitting a PR

1. Fork and create a branch: `git checkout -b add-time-series-forecasting`.
2. Add or edit your skill under `skills/`.
3. Run `node scripts/validate-skills.mjs` until it passes.
4. Commit with a clear message: `add time-series-forecasting skill`.
5. Open a PR and fill out the checklist. CI must be green to merge.

## Code of conduct

Be respectful and constructive. We're here to build something genuinely useful for the ML + agents community.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](./LICENSE).
