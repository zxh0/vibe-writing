# git与工作区（git and the Workspace）

用户要看的不是文件内容，是改了什么。这一章把git放到Agent的一等公民位置上。

## 为什么Coding Agent的输出其实是diff

用户真正读的是改了什么，不是改完长什么样。

## 读

`git status`、`git diff`、`git log`当上下文，比读整个文件便宜得多。

## 写

什么时候commit、message谁写、要不要自动提交。

## 隔离

worktree、临时分支、容器。并行任务怎么不打架。

## 回滚

checkpoint和rewind，每一步都能退回去。用快照、commit还是stash实现。

## 危险的git操作

`reset --hard`、force push、rebase，权限规则怎么写。

## 代码实现

## 代码效果

## 对照

Claude Code的rewind、Codex的worktree、Aider的自动commit。

## 本章小结
