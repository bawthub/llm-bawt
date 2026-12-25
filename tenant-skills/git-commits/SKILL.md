---
name: git-commits
description: Commit, branch and push changes in the user's own Git repositories with plain git. Use for staging, commits, branches, integration and pushes.
---

# Git workflow

Work in the user's repositories with plain `git`. The repository's own rules come first: read its contributing guide, agent instructions and hooks, and match its branch names and commit style.

## Before you change anything

Run `git status` and `git branch --show-current`. Changes you didn't make belong to the user or another bot: leave them alone, and never discard, stash or commit them to get a clean tree.

All bots here share the same files. When a checkout has someone else's changes, or another bot is working in it, use your own worktree beside it:

```sh
git -C <repo> fetch origin
git -C <repo> worktree add -b <branch> <path> origin/<default-branch>
```

Remove it with `git worktree remove <path>` once its work is pushed or merged. If git refuses because there are uncommitted changes, look at them instead of forcing it.

## Commit

Edit files with Edit/Write so the changes show in BawtHub's changes panel. Don't start new work on the default branch unless the user or the repository works that way; create a branch with `git switch -c <branch>`.

1. Review `git diff`, and run the tests and checks that cover the change.
2. Stage only the intended files by path: `git add -- <paths>`. Never stage `.env` files, keys or other secrets.
3. Check `git diff --cached`, write the message to a file outside the repository, and commit with `git commit -F <file>`.
4. Confirm the result with `git show --stat`.

Replace, don't add beside. Before writing new code, search the repository for something that already does the job. Extend it, or move its callers over and delete the old version in the same change, along with anything your change leaves unused. If the old version can't go yet, tell the user what is left.

One commit holds one coherent change. Keep the subject around 70 characters, say what changed, and explain the reason in the body when it isn't obvious. Name the BawtHub task (`TASK-N`) when there is one and the repository's style allows it. If git has no author name or email, ask the user which to use; don't invent one or change their global configuration.

Don't bypass hooks with `--no-verify`. Fix what they report, or tell the user why you can't.

## Push and integrate

Push when the user asked for it or the task includes it: `git push -u origin <branch>`. Open a pull request if the repository uses them. If the push is rejected, fetch, rebase or merge your own branch, rerun the affected tests, and push again. Then confirm the remote has your commit, and check its CI if it has any.

Don't force-push a shared branch, rewrite published history, delete someone's branch or discard their work unless the user explicitly asks. Pushing code and deploying it are separate steps.

If GitHub refuses access, the user can connect it in **Settings › Integrations**, under **Code hosting**. Never ask for a token in chat or put one in a command or remote URL.

Get an [independent review](../peer-review/SKILL.md) when a mistake could lose data, leak a credential or take something down. Tell the user the branch, the commit and which checks ran.
