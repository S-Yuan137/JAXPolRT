# 发布版本

[English](releasing.md) · 简体中文

从通过检验的 `main` 提交构建 wheel 和源码包。GitHub 的 `vX.Y.Z` 标签与 `pyproject.toml` 中的版本对应，将两种分发包附在已发布的 GitHub Release 中。示例数据随源码仓库分发。[软件包元数据](../pyproject.toml) · [示例数据](../examples/data/README.zh-CN.md)

## 授权 PyPI 发布

在 GitHub 仓库打开 **Settings → Environments → New environment**，新建 `pypi` 环境，并将部署分支设为 `main`。[GitHub 环境设置](https://github.com/S-Yuan137/JAXPolRT/settings/environments)

用自己的账户登录 PyPI。首次发布时，在账户的发布设置中添加待创建项目的可信发布者。已有项目由项目所有者在该项目的设置中添加发布者。选择 GitHub Actions 并填写以下信息。[PyPI 发布设置](https://pypi.org/manage/account/publishing/) · [PyPI Trusted Publishing 指南](https://docs.pypi.org/trusted-publishers/)

PyPI 上的分发文件可公开下载。访问私有 GitHub 仓库及其文档需要 GitHub 授权。启用 PyPI 发布前，由项目所有者确认分发条款。

| 字段 | 值 |
| --- | --- |
| PyPI project name | `JAXPolRT` |
| GitHub owner | `S-Yuan137` |
| Repository | `JAXPolRT` |
| Workflow name | `publish-pypi.yml` |
| Environment | `pypi` |

工作流用 GitHub 的短期 OIDC 身份换取 PyPI 上传权限。

## 发布已验证的分发包

在 GitHub Actions 中打开发布工作流，选择 `main` 并输入已发布的 GitHub 标签。也可以用 GitHub CLI 触发。工作流从该 GitHub Release 下载两个分发包，用 Twine 检查后上传这两份文件。[PyPI 发布工作流](https://github.com/S-Yuan137/JAXPolRT/actions/workflows/publish-pypi.yml)

```sh
gh workflow run publish-pypi.yml --repo S-Yuan137/JAXPolRT --ref main -f tag=v0.1.0
```
