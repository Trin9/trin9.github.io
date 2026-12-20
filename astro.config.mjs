import { satteri } from "@astrojs/markdown-satteri"
import { defineConfig } from "astro/config"
import katex from "katex"
import { figureCaptions } from "./src/markdown/figureCaptions.mjs"
import { foldableCallouts } from "./src/markdown/foldableCallouts.mjs"
import config from "./blog.config.json" with { type: "json" }

const url = new URL(process.env.BLOG_SITE ?? config.site)

function renderMath(node, context) {
  const parent = node.type === "inlineMath" ? context.parent(node) : undefined
  const standalone = parent?.type === "paragraph" && parent.children.length === 1 &&
    context.source.startsWith("$$", node.position.start.offset)

  context.replaceNode(standalone ? parent : node, {
    type: "html",
    value: katex.renderToString(node.value, {
      displayMode: node.type === "math" || standalone,
      throwOnError: false,
      strict: "ignore",
    }),
  })
}

function wrapTable(node, context) {
  context.replaceNode(node, {
    type: "element",
    tagName: "div",
    properties: { className: ["table-scroll"], tabIndex: 0, role: "region", ariaLabel: "Article table" },
    children: [node],
  })
}

export default defineConfig({
  site: url.origin,
  base: url.pathname,
  trailingSlash: "always",
  redirects: {
    "/kubernetes/controllers-in-practice": "/kubernetes/",
  },
  markdown: {
    processor: satteri({
      features: { math: true },
      hastPlugins: [
        figureCaptions,
        foldableCallouts,
        { name: "wrap-tables", element: { filter: ["table"], visit: wrapTable } },
      ],
      mdastPlugins: [{
        name: "render-math",
        options: { position: true },
        math: renderMath,
        inlineMath: renderMath,
      }],
    }),
    shikiConfig: { themes: { dark: "github-dark" }, defaultColor: false },
  },
})
