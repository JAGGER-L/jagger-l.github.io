# Jagger

用 Markdown 维护的个人技术网站。首页、分类和每篇文章都生成独立的静态 HTML，全文索引随文章一起构建。浏览器负责标签筛选、搜索和阅读动效。

## 在本地预览

使用 Node.js 24 和 npm。在项目目录运行：

```sh
npm ci
npm run dev
```

打开终端显示的本地地址。保存 Markdown 后即可刷新查看。开发预览会读取本机的设计样稿。需要核对包含样稿的编译结果时，运行 `npm run build:preview`，再运行 `npm run preview:samples`。预览产物保存在 `dist-preview/`。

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

- **标题、日期与标签**。标题可取自第一个 `#` 标题或 `title` 字段，日期使用 `YYYY-MM-DD`。标签会自动出现在分类页。搜索会查找标题、标签和正文，包括代码中的函数名。
- **固定地址**。默认取文件名，使用 `index.md` 时取所在目录名。也可以显式写 `slug: kv-cache`，修改文章标题时沿用原地址。
- **首页精选**。加 `featured: true` 即可指定精选。多篇标为精选时显示日期最新的一篇。没有指定时使用最新文章。
- **配图和链接**。例如 `![缓存示意](./cache.svg "缓存读写过程")`。文章有配图时可自动用于首页精选，也可以用 `cover` 指定图片。引用另一篇 Markdown 可使用相对路径，如 `[另一篇文章](../attention/index.md)`。
- **样稿与草稿**。`sample: true` 仅进入带样稿的本地预览。`draft: true` 会从页面和搜索索引中排除。公开仓库中已提交的文件仍然可读，私人草稿可保存在仓库外。将样稿转为公开文章时，移除 `sample`，同时检查它所链接的文章也会发布。

## 构建正式版本

```sh
npm run build
npm run preview
```

`dist/` 是将来交给 GitHub Pages 的目录。只保留样稿时，正式版会显示空文章列表。新增或修订可发布稿件后，重新构建会更新首页、分类、搜索索引、站点地图和文章页。

## GitHub Pages 发布

个人站使用公开仓库 `JAGGER-L/jagger-l.github.io` 和 GitHub 提供的域名 `jagger-l.github.io`。在仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。将稿件和配图提交到 `main` 后，工作流会安装依赖、构建并部署 `dist/`。在仓库的 **Actions** 页面可以查看每次发布的进度。另一个域名或项目子路径可通过 `SITE_URL` 和 `SITE_BASE` 配置。

[GitHub Pages 发布设置](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) · [Astro 的 GitHub Pages 部署说明](https://docs.astro.build/en/guides/deploy/github/)
