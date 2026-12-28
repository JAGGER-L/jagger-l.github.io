# Jagger

用 Markdown 维护的个人技术网站。首页、分类和每篇文章都生成独立的静态 HTML，全文索引随文章一起构建。浏览器负责标签筛选、搜索和阅读动效。

## 在本地预览

使用 Node.js 24 和 npm。在项目目录运行：

```sh
npm ci
npm run dev
```

打开终端显示的本地地址。保存 Markdown 后即可刷新查看。开发预览与正式构建使用相同的文章列表。

## 写一篇文章

在 `content/articles/` 下创建 Markdown 文件，或建立一个目录，把 `index.md` 和配图放在一起。比如 `content/articles/kv-cache/index.md` 对应 `/articles/kv-cache/`。

```markdown
---
date: 2026-11-29
tags: [推理服务, vLLM]
summary: 一轮推理中，哪些计算结果可以复用？
---

# KV cache 里究竟保存了什么？

从一轮推理开始。

## 第一步

正文写在这里。
```

- **标题、日期与标签**。标题可取自第一个 `#` 标题或 `title` 字段。两者都写时，文字应一致。日期使用 `YYYY-MM-DD`。标签会自动出现在分类页。搜索会查找标题、标签和正文，包括代码中的函数名和公式的 TeX 原文。
- **固定地址**。默认取文件名，子目录中的 `index.md` 取所在目录名，直接放在 `content/articles/index.md` 的稿件使用 `/articles/index/`。也可以显式写 `slug: kv-cache`，修改文章标题时沿用原地址。
- **首页精选**。加 `featured: true` 即可指定精选。多篇标为精选时显示日期最新的一篇。没有指定时使用最新文章。
- **配图和链接**。例如 `![缓存示意](./cache.svg "缓存读写过程")`。文章有配图时可自动用于首页精选，也可以用 `cover` 指定图片。从同级文章目录引用上面的文章时，可写 `[KV cache 里究竟保存了什么？](../kv-cache/index.md)`。
- **附件来源**。本地附件会从站点同一域名发布。只提交已审阅、来源可信的插图。静态 SVG 建议提供 `width` 和 `height` 或 `viewBox`。构建会拦截脚本、事件属性、动画和外部 `href` 等内容，但不能保证任意 SVG 安全。外来配图应先核对来源和内容，或转换为静态位图。
- **草稿**。加上 `draft: true`，本地预览和正式构建都会跳过该文。发布前移除该字段，并检查文中链接的文章是否已公开。公开仓库中已提交的文件仍然可读，私人草稿可保存在仓库外。

### 数学文章

[MLA 文章](content/articles/mla/index.md) 展示了公式、符号查询和文献的写法。

- 在文章头部设置 `math: true`，构建时由 KaTeX 排版。行内公式用 `$...$`，独立公式用各占一行的 `$$` 包围。在公式结尾加 `\tag{4.1}`，正文即可用 `[式 (4.1)](#eq-4-1)` 引用。
- 标题末尾的 `{#mla-d}` 定义固定锚点。设置 `glossary: mla-d` 后，该章节中的四列表格同时用于符号查询，依次填写符号、定义、维度或约束、跳转到正文的节号链接。
- 设置 `references: mla-references` 后，在对应标题下直接写有序文献列表。正文用 `[1](#ref-1)` 引用第一条文献，返回链接随构建生成。

## 构建正式版本

```sh
npm run build
npx playwright install --only-shell chromium
npm test
npm run preview
```

构建会生成 `dist/`，逐页检查重复 ID、站内文件和锚点。首次运行浏览器测试前安装 Chromium，后续在更新内容并构建后直接运行 `npm test`。测试会在临时端口启动预览，检查搜索重试、阅读位置和符号查询，结束后关闭预览。

维护依赖时运行 `npm audit` 和 `npm ls`。当前 `overrides` 限定在 `htmlparser2` 和 `svgo` 的依赖树内。升级上游包时，检查能否移除这些固定版本并重新验证文章、公式与 SVG。更新工作流中的 Action 时，同时核对版本注释和完整提交 SHA。

## GitHub Pages 发布

个人站使用公开仓库 `JAGGER-L/jagger-l.github.io` 和 GitHub 提供的域名 `jagger-l.github.io`。在仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。将稿件和配图提交到 `main` 后，工作流会安装依赖、构建并执行浏览器测试，通过后再部署 `dist/`。在仓库的 **Actions** 页面可以查看每次发布的进度。另一个域名或项目子路径可通过 `SITE_URL` 和 `SITE_BASE` 配置。

[GitHub Pages 发布设置](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) · [Astro 的 GitHub Pages 部署说明](https://docs.astro.build/en/guides/deploy/github/)
