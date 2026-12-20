# 发布版本

[English](releasing.md) · 简体中文

## 分支与里程碑

长期保留两条分支。日常开发使用 `extreme`，每完成并核验一个里程碑就推送到这里。`main` 是产品线，准备好发布候选版本后再通过 PR 审核合入。向 `extreme` 推送里程碑不会触发发布。

需要隔离修复时可用短期分支。先将修复纳入目标分支，线上紧急修复也要同步回 `extreme`。核实目标分支已包含改动后，清理临时分支。已发布的版本通过标签保留。

## 从拉取请求发布版本

准备新版本时，将 [pyproject.toml](../pyproject.toml) 中的 `[project].version` 调高到新的 `X.Y.Z`，并在 PR 中写清改动。日常合并保留原版本号。GitHub 会根据已合并的 PR 生成发布说明。

1. 向 `main` 提交 PR 后，[回归工作流](../.github/workflows/numerical-regression.yml)运行 CPU 回归、精度检查、静态检查和科学压力测试。只读打包任务构建源码包和 wheel，检查元数据和 README 版本链接，再安装 wheel，在源码目录外运行命令行和合成云示例。
2. 推送到 `main` 后，打包任务等待 CPU 回归和精度检查通过。已有正式发行版的版本号会跳过发布。新版本会从合并提交重新构建、复验并记录两个包的 SHA-256。[示例数据](../examples/data/README.zh-CN.md)保留在仓库中。
3. 只有 GitHub Release 任务获得仓库内容写权限。它核对附件和 `main` 最新提交，创建 `vX.Y.Z` 标签和 [GitHub Release](https://github.com/S-Yuan137/JAXPolRT/releases)，附上 wheel、源码包和 `SHA256SUMS`。若主线已有新提交，由更新的推送处理发布。手动运行回归测试不会发布。

## 手动确认发布到 PyPI

核对 GitHub Release 后，打开 [Publish a GitHub Release to PyPI](https://github.com/S-Yuan137/JAXPolRT/actions/workflows/publish-pypi.yml)，点击 **Run workflow**，选择 `main`，填写已发布的标签并确认。此次手动运行即授权发布到 PyPI。工作流对照 `SHA256SUMS` 核验两个包，通过 Twine 检查后，经 `pypi` 环境上传同一份文件。完成后在 [PyPI](https://pypi.org/project/JAXPolRT/) 核对版本和链接。GitHub README 的更新会随下一次版本发布出现在 PyPI。

## 发布中断时如何恢复

先查看 [Actions](https://github.com/S-Yuan137/JAXPolRT/actions/workflows/numerical-regression.yml) 日志和发布页。遇到同名草稿或仅有标签的未发布版本，工作流会停止并保留现场。核对目标提交，确认是废弃的草稿或未发布标签后才清理。回到原先的 `main` 推送记录，重新运行失败任务。若构建附件已过期，重新运行全部任务。已发布标签不得改指其他提交。若仅 PyPI 失败，请先检查 PyPI 已接收的文件，再决定是否重新触发手动工作流。

## 授权 PyPI 发布

在 GitHub 仓库打开 **Settings → Environments → New environment**，新建 `pypi` 环境，并将部署分支设为 `main`。[GitHub 环境设置](https://github.com/S-Yuan137/JAXPolRT/settings/environments)

用自己的账户登录 PyPI。首次发布时，在账户的发布设置中添加待创建项目的可信发布者。已有项目由项目所有者在该项目的设置中添加发布者。选择 GitHub Actions 并填写以下信息。[PyPI 发布设置](https://pypi.org/manage/account/publishing/) · [PyPI Trusted Publishing 指南](https://docs.pypi.org/trusted-publishers/)

PyPI 上的分发文件可公开下载。确认发布说明和文档链接指向同一版本标签。启用 PyPI 发布前，由项目所有者确认分发条款。

| 字段 | 值 |
| --- | --- |
| PyPI project name | `JAXPolRT` |
| GitHub owner | `S-Yuan137` |
| Repository | `JAXPolRT` |
| Workflow name | `publish-pypi.yml` |
| Environment | `pypi` |

工作流用 GitHub 的短期 OIDC 身份换取 PyPI 上传权限。
