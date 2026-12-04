import config from "../blog.config.json" with { type: "json" }

export const posts = Object.entries(import.meta.glob("./articles/**/*.md", { eager: true }))
  .map(([file, module]) => ({ path: file.slice("./articles/".length, -3), ...module }))
  .sort((a, b) => publicationDate(b.frontmatter.date).localeCompare(publicationDate(a.frontmatter.date))
    || a.frontmatter.title.localeCompare(b.frontmatter.title))

export const sectionCounts = new Map()
for (const { path } of posts) {
  const parts = path.split("/")
  for (let depth = 1; depth < parts.length; depth++) {
    const section = parts.slice(0, depth).join("/")
    sectionCounts.set(section, (sectionCounts.get(section) ?? 0) + 1)
  }
}
export const sections = [...sectionCounts.keys()].sort()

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
