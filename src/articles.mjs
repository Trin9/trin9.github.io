import config from "../blog.config.json" with { type: "json" }

export const collections = Object.entries(config.collections)
export const defaultCollection = "tech"

export const posts = Object.entries(import.meta.glob("./articles/**/*.md", { eager: true }))
  .map(([file, module]) => ({ path: file.slice("./articles/".length, -3), ...module }))
  .sort((a, b) => publicationDate(b.frontmatter.date).localeCompare(publicationDate(a.frontmatter.date))
    || a.path.localeCompare(b.path))

export const sections = [...new Set([
  ...Object.keys(config.collections),
  ...posts.flatMap(({ path }) => {
    const parts = path.split("/")
    return parts.slice(0, -1).map((_, index) => parts.slice(0, index + 1).join("/"))
  }),
])].sort()

export function collectionFor(path) {
  const first = path.split("/")[0]
  return Object.hasOwn(config.collections, first) ? first : defaultCollection
}

export function postsIn(section) {
  if (Object.hasOwn(config.collections, section)) {
    return posts.filter(post => collectionFor(post.path) === section)
  }
  return posts.filter(post => post.path.startsWith(section + "/"))
}

export function tagsFor(entries) {
  return [...new Set(entries.flatMap(({ frontmatter }) => frontmatter.tags ?? []))]
    .sort((a, b) => a.localeCompare(b))
}

function addFolder(branch, path) {
  if (!branch.folders.has(path)) branch.folders.set(path, { path, folders: new Map(), posts: [] })
  return branch.folders.get(path)
}

export function topicTree(collection) {
  const root = { folders: new Map(), posts: [] }
  for (const post of collection ? postsIn(collection) : posts) {
    const parts = post.path.split("/")
    const group = collectionFor(post.path)
    let branch = collection ? root : addFolder(root, group)
    const offset = parts[0] === group ? 1 : 0
    for (let index = offset; index < parts.length - 1; index++) {
      branch = addFolder(branch, parts.slice(0, index + 1).join("/"))
    }
    branch.posts.push(post)
  }
  return root
}

export function publicationDate(value) {
  if (value instanceof Date) return Number.isNaN(value.getTime()) ? "" : value.toISOString().slice(0, 10)
  return typeof value === "string" ? value.match(/^\d{4}-\d{2}-\d{2}/)?.[0] ?? "" : ""
}

export function titleFor(path) {
  return config.collections[path] ?? config.sections[path] ?? path.split("/").at(-1)
}

export function href(path = "") {
  const base = import.meta.env.BASE_URL.replace(/\/$/, "")
  return path ? base + "/" + path + "/" : base + "/"
}

export function collectionHref(collection) {
  return href(collection === defaultCollection ? "" : collection)
}
