# 技术笔记

Obsidian 保留底稿。此仓库保存公开文章、图片和构建配置，GitHub Actions 从 `main` 部署到 GitHub Pages。

## 发布一篇

在博客仓库目录执行。文件名重名时，传相对于 vault 根目录的路径。

```powershell
./Astro-Push.ps1 03_scheduler.md
./Astro-Push.ps1 'Tech/AI/inferenceEngine/vllmSourceCode/03_scheduler.md' -Local
```

也可使用 `npm run publish -- 03_scheduler.md`。加 `--local` 只更新本地文章和 `dist/`。默认命令在本地构建成功后提交该篇文章及其资源，并推送到 `origin/main`。若要查看推送后的部署结果，打开 GitHub 仓库的 Actions。

## Obsidian 属性

```yaml
---
title: vLLM Scheduler 调度逻辑解析
description: 请求队列、Token 预算与 KV Cache 分配
tags: [vllm, scheduler]
blog:
  section: vllm/scheduler
  slug: vllm-v1-scheduler
  images:
    default:
      width: 640
      collapse: false
    scheduler-overview.png:
      width: 520
      collapse: true
      summary: 展开调度流程概览
  diagrams:
    default:
      width: 100%
    "2":
      caption: 请求状态变化
      collapse: true
  links:
    已发布的关联笔记: https://你的博客.example/关联文章/
---
```

- `blog.section` 是相对博客根网址的分类路径。示例自动生成 `/vllm/` 与 `/vllm/scheduler/` 两级导航。分类的显示名可在 `blog.config.json` 的 `sections` 中设置。
- `blog.slug` 是文章 URL 的最后一段。分类和 slug 使用小写 ASCII 字母、数字与连字符。可用 `blog.site` 声明文章所对应的博客根网址，脚本会校验它与配置一致。日常话题标签放在 `tags`。
- 图片单独占一段，可以用 `![[scheduler-overview.png]]`、`![[scheduler-overview.png|520]]` 或标准 Markdown 图片。内嵌宽度优先，然后读取按图片路径设置的属性，再读取默认值。宽度支持整数像素、`px` 和百分比，图片始终受正文宽度限制。
- `plantuml` 或 `puml` 围栏本地渲染为 SVG。可用 `blog.diagrams` 按图表顺序设置标题、宽度和折叠。PlantUML 沙箱会拒绝读取本地或远程 include。
- 标准公开链接保留。对于 Obsidian 笔记链接或指向 `.md` 的链接，用 `blog.links` 指定公开地址。脚本遇到未映射的笔记链接会停在本地。
- 已发布文章的分类与 slug 建议固定。改变 URL 会写入新路径，旧 URL 可在仓库里另行处理。

## 新机器配置

1. 安装 Node.js 24、npm、Git 和 Java。执行 `npm ci`。
2. 设置 `OBSIDIAN_VAULT`，或在本地 `.tools/vault-path` 写入 vault 的绝对路径。
3. 从 [PlantUML Releases](https://github.com/plantuml/plantuml/releases) 下载 JAR，放在 `.tools/plantuml.jar`，或用 `PLANTUML_JAR` 指定。可用 `PLANTUML_JAVA` 指定 Java。Windows 包装脚本也识别 `.tools/node-path` 和 `.tools/java-path`。
4. 确认 Git 已能推送到博客仓库，`blog.config.json` 的 `site` 和 `repository` 分别填写 Pages 根网址与仓库地址。在 GitHub 的 **Settings → Pages → Source** 选择 **GitHub Actions**。
5. 使用 `npm run dev` 本地预览。站点有子路径时，以 Astro 打印的地址为准。
