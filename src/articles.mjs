import config from "../blog.config.json" with { type: "json" }

export const posts = Object.entries(import.meta.glob("./articles/**/*.md", { eager: true }))
  .map(([file, module]) => ({ path: file.slice("./articles/".length, -3), ...module }))
  .sort((a, b) => publicationDate(b.frontmatter.date).localeCompare(publicationDate(a.frontmatter.date))
    || a.frontmatter.title.localeCompare(b.frontmatter.title))

export const sections = [...new Set(posts.flatMap(({ path }) =>
  path.split("/").slice(0, -1).map((_, i, segments) => segments.slice(0, i + 1).join("/"))
))].sort()

export function publicationDate(value) {
  if (value instanceof Date) return Number.isNaN(value.getTime()) ? "" : value.toISOString().slice(0, 10)
  return typeof value === "string" ? value.match(/^\d{4}-\d{2}-\d{2}/)?.[0] ?? "" : ""
}

export function titleFor(path) {
  return config.sections[path] ?? path.split("/").at(-1)
}

export function href(path = "") {
  const base = import.meta.env.BASE_URL.replace(/\/$/, "")
  return path ? `${base}/${path}/` : `${base}/`
}
