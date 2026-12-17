# GPU backend: NEST GPU history {#devdoc_gpu_backend_history}

The GPU backend of NEST is a new implementation that follows the design of
[NEST GPU](https://github.com/nest/nest-gpu). No NEST GPU source file is
imported. To keep the contributions and contributors of NEST GPU in the history
of the backend, the development history of NEST GPU is recorded in NEST's
history through a merge commit.

## What was merged

| Item | Value |
|---|---|
| Repository | https://github.com/nest/nest-gpu |
| Branch | `dev_sapi` |
| Tip | `cc0d5fc3cc23a3cf62f8b5c6ae53d3ab41a14972` |
| Commits | 1305 (including the whole of `main`, tip `9b490e7`, which is an ancestor of `dev_sapi`) |
| Merge commit | `chore(history): record NEST GPU development history` |

## How it was merged

```bash
git remote add nest-gpu https://github.com/nest/nest-gpu.git
git fetch --no-tags nest-gpu dev_sapi main
git merge -s ours --no-ff --allow-unrelated-histories nest-gpu/dev_sapi
```

The `ours` strategy keeps the tree of the merge commit identical to its first
(NEST) parent:
- no file of NEST GPU enters the tree;
- no build, check or test of NEST is affected;
- the NEST GPU commits keep their original SHAs and authors, so references to
  NEST GPU pull requests and commits stay valid.

Later NEST GPU commits can be recorded the same way, with another `-s ours`
merge of the new tip.

## Browsing the NEST GPU history

Let `M` be the merge commit (`git log --merges --grep="record NEST GPU" -1`).

```bash
git log --oneline M^2                     # all NEST GPU commits
git shortlog -sne M^2                     # NEST GPU contributors
git show cc0d5fc:src/nestgpu.cu           # a NEST GPU file at the merged tip
git log --full-history -- CMakeLists.txt  # path history including NEST GPU commits
```

Because the merge commit is identical to its first parent, git's default
history simplification hides the NEST GPU commits from path-limited logs such as
`git log -- CMakeLists.txt`. Add `--full-history` to see them.

## Never squash or rebase

The NEST GPU history exists only as the second parent of the merge commit.
Squashing or rebasing the branch that carries it drops that parent and with it
the whole history. Therefore:
- the GPU backend branch is never rebased or squashed; upstream changes are
  merged into it;
- the pull request that brings the backend into `main` is merged with a merge
  commit, never with "Squash and merge" or "Rebase and merge".
