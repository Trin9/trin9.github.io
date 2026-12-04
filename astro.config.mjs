import { defineConfig } from "astro/config"
import config from "./blog.config.json" with { type: "json" }

const url = new URL(process.env.BLOG_SITE ?? config.site)
export default defineConfig({
  site: url.origin,
  base: url.pathname,
  trailingSlash: "always",
  markdown: {
    shikiConfig: { themes: { light: "github-light", dark: "github-dark" }, defaultColor: false },
  },
})
