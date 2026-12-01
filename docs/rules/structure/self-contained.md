---
id: structure/self-contained
rule: The repository depends only on itself and named sibling repositories: no home paths, and the agent configuration is public and portable.
applies-to:
  - "**"
enforced-by: //:lint_standards (check_repo_portability, check_settings_come_from_the_dev_config), //:portable_agent_files
---
## Good

A hook resolves through `$CLAUDE_PROJECT_DIR`; a site's locations come from the dev config.

## Bad

A machine's home path as a tool's default.
