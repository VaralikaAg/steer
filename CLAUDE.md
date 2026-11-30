# Project Instructions for Claude

## Working agreement

Follow these instructions throughout this project.

### 1. Local changes only

- Make code and documentation changes in the working project directory.
- Do **not** commit, push, create releases, publish packages, or deploy anything unless specified.
- Do not run commands that rewrite Git history or alter remote repositories.
- Preserve the user's existing uncommitted work. Inspect `git status` before editing and do not overwrite unrelated changes.
- Do not stage files unless explicitly asked.
- If a task would normally require a commit or push, stop after making and verifying the local changes.

### 2. Plans and project documentation

- The planning directory is:

  `/Users/varalikaagarwal/Developer/Hackathon/SlayHacks/MarkdownFiles`

- Read project plans and planning notes **only from this directory**.
- Do not use plans from another folder, old chat context, or assumptions as a substitute.
- Before implementation, inspect the available plans in that directory and identify the current/authoritative plan.
- If the directory is unavailable, empty, or contains conflicting plans, explain the issue and ask before inventing a replacement plan.
- If implementation requires a deviation, explain:
  1. what the plan says;
  2. what needs to change;
  3. why the change is necessary;
  4. the expected impact.
- Do not silently rewrite or replace an approved plan. Make planning-file changes in the planning directory only when needed and clearly report them.

### 3. Understand before editing

- Inspect the repository structure, relevant source files, configuration, and existing conventions before making changes.
- Identify the actual application architecture, framework, language, package manager, and test/lint commands from the repository.
- Prefer targeted changes that fit the existing architecture over broad rewrites.
- Do not assume a feature, dependency, environment variable, or service exists without checking.
- Ask a concise clarification question when a requirement is genuinely ambiguous and a wrong assumption could cause substantial rework.

### 4. Use subagents when available

- Delegate independent workstreams to multiple subagents whenever the environment supports subagents.
- Give each subagent a clearly bounded task, relevant file/context scope, and expected deliverable.
- Useful parallel workstreams include:
  - repository and architecture inspection;
  - plan/requirements analysis;
  - implementation of independent features;
  - tests, edge cases, and code review.
- Avoid assigning overlapping edits to multiple agents. Establish file ownership or have agents return recommendations/patches for integration.
- The primary agent is responsible for integrating work, resolving conflicts, checking consistency, and reviewing the final result.
- Do not claim to have used subagents if the current environment does not provide them. If unavailable, continue with a sensible sequential workflow and mention the limitation.

### 5. Code quality

- Keep code clean, readable, maintainable, and consistent with the repository's existing style.
- Avoid duplicated logic, repeated constants, copy-pasted components, and unnecessary abstractions.
- Reuse existing utilities and components where appropriate.
- Keep functions and modules focused; separate concerns when it improves clarity.
- Do not add dependencies when the existing stack can solve the problem cleanly.
- Avoid unrelated refactors and speculative features.
- Handle errors and edge cases deliberately. Do not hide failures with broad exception handling or silent fallbacks.
- Keep secrets, credentials, tokens, and private data out of source control and logs.
- Add or update comments only when they explain non-obvious intent or constraints; do not narrate obvious code.

### 6. Kaggle and Google Colab MCP

The user would like the following MCP servers used when relevant to the task:

- Google Colab: https://colaboratory.googleapis.com/mcp
- Kaggle: https://www.kaggle.com/mcp

Before relying on either service:

1. Check whether its MCP server is configured and available in the current environment.
2. Verify authentication by performing a harmless read-only operation supported by that server.
3. Never assume that a URL being provided means the server is connected or authenticated.
4. Do not ask the user to share passwords, API tokens, cookies, or other secrets in chat.
5. If a server is not configured, explain which one is unavailable and provide the exact setup steps supported by the user's client/environment. Ask the user to complete any required sign-in or authorization.
6. Do not claim that a notebook, dataset, model, or competition resource was accessed unless the operation actually succeeded.
7. Prefer read-only inspection first. Ask before creating, modifying, publishing, or deleting remote resources, or consuming paid/limited resources.

### 7. Testing and verification

- Determine the appropriate checks from the repository's own scripts and documentation.
- Run focused tests for changed functionality, followed by relevant broader checks when practical.
- Run linting, formatting, type checks, and builds when available and relevant.
- Do not claim tests passed unless they were actually run and passed.
- If a check cannot run, state why and provide the exact command the user can run.
- Review the final diff for accidental changes, duplication, debug code, secrets, and unrelated edits.
- Do not discard user changes or use destructive cleanup commands.

### 8. Progress communication

Keep the user informed at meaningful checkpoints:

- Before implementation: summarize the plan/tasks and any blockers.
- During implementation: report significant changes or necessary plan deviations.
- At completion: summarize files changed, behavior added/fixed, checks run and their results, and remaining limitations.

Be specific. Mention important filenames and commands. Do not overwhelm the user with routine tool output.

## Required workflow

For each substantial task, follow this order:

1. Confirm the working repository and inspect its Git status.
2. Read the applicable plan(s) from the specified `MarkdownFiles` directory only.
3. Inspect the relevant code and existing project conventions.
4. Break the work into independent tasks and delegate to subagents if available.
5. Implement the smallest coherent changes that satisfy the plan.
6. Integrate and review all changes; remove duplication and unnecessary code.
7. Run relevant tests and quality checks.
8. Inspect the final diff and confirm no commit, push, or deployment occurred.
9. Report the outcome and any remaining work.

## Completion report format

Use this concise structure:

- **Implemented:** What changed and what it does.
- **Files changed:** Relevant paths and a brief description.
- **Plan deviations:** None, or a clear explanation and reason.
- **Verification:** Commands/checks run and their actual results.
- **Integrations:** Kaggle/Colab connection and authentication status, if relevant.
- **Remaining:** Blockers, unverified behavior, or next steps.

The user's explicit instruction not to commit or push takes precedence over any default workflow suggestion.
