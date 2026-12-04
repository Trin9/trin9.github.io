import { createHash } from "node:crypto"
import { spawnSync } from "node:child_process"
import { existsSync, mkdirSync, readFileSync, readdirSync, realpathSync, unlinkSync, writeFileSync } from "node:fs"
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from "node:path"
import { fileURLToPath } from "node:url"
import remarkGfm from "remark-gfm"
import remarkParse from "remark-parse"
import { unified } from "unified"
import { parse, stringify } from "yaml"

const root = fileURLToPath(new URL("../", import.meta.url))
const config = JSON.parse(readFileSync(join(root, "blog.config.json"), "utf8"))
const parser = unified().use(remarkParse).use(remarkGfm)
const routePattern = /^[a-z0-9]+(?:-[a-z0-9]+)*(?:\/[a-z0-9]+(?:-[a-z0-9]+)*)*$/
const imageExtensions = new Set([".png", ".jpg", ".jpeg", ".webp", ".svg", ".avif", ".gif"])

function readText(file) {
  return readFileSync(file, "utf8").replace(/^\uFEFF/, "").replace(/\r\n/g, "\n")
}

function inside(directory, file) {
  const path = relative(directory, file)
  return path !== ".." && !path.startsWith(".." + sep) && !isAbsolute(path)
}

function* files(directory) {
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    if (entry.name.startsWith(".") || entry.name === "node_modules") continue
    const path = join(directory, entry.name)
    if (entry.isDirectory()) yield* files(path)
    if (entry.isFile()) yield path
  }
}

function findFile(vault, directory, input, extensions) {
  const target = decodeURI(input).replace(/\\/g, "/")
  const name = basename(target)
  const names = !extname(name) && extensions.size === 1
    ? [name + [...extensions][0]] : [name]
  for (const candidate of [resolve(directory, target), resolve(vault, target)]) {
    for (const path of [candidate, ...names.filter((item) => item !== name).map((item) => join(dirname(candidate), item))]) {
      if (!inside(vault, path)) throw new Error("路径超出 vault：" + input)
      if (!existsSync(path) || !extensions.has(extname(path).toLowerCase())) continue
      const actual = realpathSync(path)
      if (inside(vault, actual) && !relative(vault, actual).split(sep).some((part) => part.startsWith("."))) return actual
      throw new Error("路径指向 vault 外部：" + input)
    }
  }
  if (!target.includes("/")) {
    const matches = [...files(vault)].filter((file) => names.includes(basename(file)) &&
      extensions.has(extname(file).toLowerCase()))
    if (matches.length === 1) return matches[0]
    if (matches.length > 1) throw new Error("重名文件，请用 vault 内的相对路径：" + input)
  }
  throw new Error("找不到文件：" + input)
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char])
}

function safeLink(url) {
  if (typeof url !== "string" || !/^(https?:\/\/|mailto:|#|\.\.?\/)/i.test(url)) {
    throw new Error("链接需要使用公开 https URL、页内锚点或相对 URL：" + url)
  }
  return url
}

function figure(url, label, { width, collapse = false, summary = label } = {}) {
  const unit = typeof width === "number" ? width + "px" : width
  if (unit != null && (typeof unit !== "string" || !/^[1-9]\d*(?:px|%)$/.test(unit))) {
    throw new Error("图片宽度需要正整数、px 或百分比：" + width)
  }
  if (typeof collapse !== "boolean") throw new Error("collapse 需要 true 或 false")
  const style = unit ? ' style="width:' + unit + '"' : ""
  const caption = label ? "<figcaption>" + escapeHtml(label) + "</figcaption>" : ""
  const output = '<figure><img src="' + escapeHtml(url) + '" alt="' + escapeHtml(label) +
    '" loading="lazy"' + style + ">" + caption + "</figure>"
  return collapse ? "<details><summary>" + escapeHtml(summary || "查看图片") + "</summary>" + output + "</details>" : output
}

function execute(command, args, options = {}) {
  const result = spawnSync(command, args, { cwd: root, windowsHide: true, ...options })
  if (result.error) throw result.error
  if (result.status !== 0) {
    throw new Error(command + " 执行失败" + (result.stderr ? "：" + result.stderr.toString().trim() : ""))
  }
  return result.stdout
}

function plantuml(code) {
  const jar = process.env.PLANTUML_JAR ?? join(root, ".tools", "plantuml.jar")
  if (!existsSync(jar)) throw new Error("请在 .tools/plantuml.jar 放置 PlantUML，或设置 PLANTUML_JAR")
  const source = code.includes("@startuml") ? code : "@startuml\n" + code + "\n@enduml"
  const svg = execute(process.env.PLANTUML_JAVA ?? "java",
    ["-Dfile.encoding=UTF-8", "-DPLANTUML_SECURITY_PROFILE=SANDBOX", "-jar", jar,
      "-charset", "UTF-8", "-failfast2", "-tsvg", "-pipe"],
    { input: source, maxBuffer: 16 * 1024 * 1024 })
  if (!/<svg\b/.test(svg.toString("utf8"))) throw new Error("PlantUML 未生成 SVG")
  return svg
}

function convert({ body, vault, note, route, blog }) {
  const assets = new Map()
  const edits = []
  const definitions = new Map()
  let diagram = 0
  const prefix = "../".repeat(route.split("/").length) + "media/" + route + "/"

  function asset(data, extension) {
    const hash = createHash("sha256").update(data).digest("hex").slice(0, 20)
    const filename = hash + extension
    assets.set(filename, data)
    return prefix + filename
  }

  function image(target, label, width) {
    const local = !/^https?:\/\//i.test(target)
    const file = local ? findFile(vault, dirname(note), target, imageExtensions) : null
    const url = file ? asset(readFileSync(file), extname(file).toLowerCase()) : safeLink(target)
    const options = { ...blog.images?.default, ...blog.images?.[target] }
    return figure(url, options.caption ?? label, { ...options, width: width ?? options.width })
  }

  function link(target, label, wikilink = false) {
    const plainTarget = target.split("#")[0]
    const mapped = blog.links?.[target] ?? blog.links?.[plainTarget]
    if (mapped) {
      const hash = target.slice(plainTarget.length)
      const url = hash && !mapped.includes("#") ? mapped + hash : mapped
      return '<a href="' + escapeHtml(safeLink(url)) + '">' + escapeHtml(label) + "</a>"
    }
    if (target.startsWith("#")) {
      if (!wikilink) return null
      const anchor = target.slice(1).trim().toLowerCase().replace(/\s+/g, "-")
      return '<a href="#' + escapeHtml(encodeURIComponent(anchor)) + '">' + escapeHtml(label) + "</a>"
    }
    if (wikilink || (!/^(https?:|mailto:|tel:)/i.test(target) && /\.md(?:#|$)/i.test(target))) {
      throw new Error("请在 blog.links 为笔记链接指定公开地址：" + target)
    }
    return null
  }

  function edit(node, replacement) {
    edits.push([node.position.start.offset, node.position.end.offset, replacement])
  }

  function visit(node) {
    if (node.type === "code" && ["plantuml", "puml"].includes(node.lang?.toLowerCase())) {
      diagram++
      const options = { ...blog.diagrams?.default, ...blog.diagrams?.[diagram] }
      edit(node, figure(asset(plantuml(node.value), ".svg"),
        options.caption ?? "PlantUML 图 " + diagram, options))
      return
    }
    if (node.type === "code") {
      const original = body.slice(node.position.start.offset, node.position.end.offset)
      const cleaned = original.replace(/[ \t]+$/gm, "")
      if (cleaned !== original) edit(node, cleaned)
      return
    }
    if (node.type === "inlineCode") return
    if (node.type === "paragraph" && node.children.length === 1) {
      const child = node.children[0]
      const embed = child.type === "text" && /^!\[\[([^\]|#]+)(?:\|([^\]]+))?\]\]$/.exec(child.value)
      if (embed) {
        const size = /^\d+(?:px|%)?$/.test(embed[2] ?? "") ? embed[2] : undefined
        edit(node, image(embed[1], size ? basename(embed[1]) : (embed[2] ?? basename(embed[1])),
          /^\d+$/.test(size ?? "") ? Number(size) : size))
        return
      }
      if (child.type === "image" || child.type === "imageReference") {
        edit(node, image(child.url ?? definitions.get(child.identifier), child.alt || "图片"))
        return
      }
    }
    if (node.type === "image" || node.type === "imageReference") {
      throw new Error("将图片放到独立段落后即可应用尺寸与折叠属性：" + node.alt)
    }
    if (node.type === "link" || node.type === "linkReference") {
      const target = node.url ?? definitions.get(node.identifier)
      const label = node.children.map(({ value }) => value ?? "").join("")
      const replacement = link(target, label || target)
      if (replacement) edit(node, replacement)
      return
    }
    if (node.type === "text") {
      const raw = body.slice(node.position.start.offset, node.position.end.offset)
      for (const match of raw.matchAll(/(?<!\\)(!?)\[\[([^\]|\n]+)(?:\|([^\]\n]+))?\]\]/g)) {
        if (match[1]) throw new Error("请将 Obsidian 图片嵌入放到独立段落：" + match[2])
        const offset = node.position.start.offset + match.index
        edits.push([offset, offset + match[0].length, link(match[2], match[3] ?? match[2], true)])
      }
    }
    for (const child of node.children ?? []) visit(child)
  }

  const ast = parser.parse(body)
  const comments = [...body.matchAll(/%%/g)].map((match) => match.index)
  const codeRanges = []
  function collectCode(node) {
    if (node.type === "code" || node.type === "inlineCode") {
      codeRanges.push([node.position.start.offset, node.position.end.offset])
    }
    for (const child of node.children ?? []) collectCode(child)
  }
  if (comments.length) {
    collectCode(ast)
    if (comments.some((offset) => !codeRanges.some(([start, end]) => start <= offset && offset < end))) {
      throw new Error("发布前请移除正文中的 Obsidian 隐藏注释（%%）。")
    }
  }
  for (const child of ast.children) {
    if (child.type === "definition") definitions.set(child.identifier, child.url)
  }
  if (ast.children[0]?.type === "heading" && ast.children[0].depth === 1) edit(ast.children.shift(), "")
  visit(ast)
  for (const [start, end, replacement] of edits.sort((a, b) => b[0] - a[0])) {
    body = body.slice(0, start) + replacement + body.slice(end)
  }
  return { content: body.trim() + "\n", assets }
}

function git(args) {
  return execute("git", args).toString().trim()
}

function main() {
  const [input, ...options] = process.argv.slice(2)
  if (!input || options.some((option) => option !== "--local")) {
    throw new Error("用法：npm run publish -- <文件名或相对 vault 的路径> [--local]")
  }
  const vaultFile = join(root, ".tools", "vault-path")
  const vaultPath = process.env.OBSIDIAN_VAULT ?? (existsSync(vaultFile) && readText(vaultFile).trim())
  if (!vaultPath) throw new Error("请设置 OBSIDIAN_VAULT 或在 .tools/vault-path 写入 vault 路径")
  const vault = realpathSync(vaultPath)
  const note = findFile(vault, vault, input, new Set([".md"]))
  const source = readText(note)
  const header = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(source)
  const metadata = (header ? parse(header[1]) : null) ?? {}
  const blog = metadata.blog ?? {}
  const body = source.slice(header?.[0].length ?? 0).trimStart()
  const title = metadata.title ?? /^#\s+(.+)$/m.exec(body)?.[1]
  const slug = blog.slug ?? basename(note, ".md").toLowerCase()
  const route = [blog.section ?? "", slug].filter(Boolean).join("/")
  if (typeof title !== "string" || !title.trim()) throw new Error("缺少文章标题")
  if (metadata.tags != null && (!Array.isArray(metadata.tags) || metadata.tags.some((tag) => typeof tag !== "string"))) {
    throw new Error("tags 需要是文本列表")
  }
  if (!routePattern.test(route) || !routePattern.test(slug) || slug.includes("/") ||
    ["media", "_astro"].includes(route.split("/")[0])) {
    throw new Error("blog.section 和 blog.slug 只接受小写英文、数字及连字符，分类层级用 / 分隔")
  }
  if (blog.site && new URL(blog.site, config.site).href.replace(/\/$/, "") !== config.site.replace(/\/$/, "")) {
    throw new Error("blog.site 与此博客的 blog.config.json 不匹配")
  }
  const local = options.includes("--local")
  if (!local) {
    const origin = git(["remote", "get-url", "--push", "origin"])
    if (!config.repository || origin.replace(/\.git$/, "") !== config.repository) {
      throw new Error("origin 与 blog.config.json 的 repository 不匹配")
    }
    if (git(["branch", "--show-current"]) !== "main") throw new Error("发布需要在 main 分支执行")
    if (git(["diff", "--cached", "--name-only"])) throw new Error("请先处理暂存区里的修改")
  }

  const article = "src/articles/" + route + ".md"
  const media = "public/media/" + route
  const articlePath = join(root, article)
  const mediaPath = join(root, media)
  const sourceId = createHash("sha256").update(relative(vault, note).split(sep).join("/")).digest("hex")
  if (existsSync(articlePath)) {
    const previous = readText(articlePath)
    const previousId = /^sourceId: (.+)$/m.exec(previous)?.[1]
    if (previousId !== sourceId) throw new Error("该文章地址已被另一个源文件占用：" + route)
  }
  const { content, assets } = convert({ body, vault, note, route, blog })
  const frontmatter = { title, date: metadata.date, description: metadata.description, tags: metadata.tags, sourceId }
  for (const key of Object.keys(frontmatter)) {
    if (frontmatter[key] == null) delete frontmatter[key]
  }
  const oldArticle = existsSync(articlePath) ? readFileSync(articlePath) : null
  const oldAssets = new Map()
  if (existsSync(mediaPath)) {
    for (const entry of readdirSync(mediaPath, { withFileTypes: true })) {
      if (entry.isFile() && /^[0-9a-f]{20}\.[a-z]+$/.test(entry.name)) {
        oldAssets.set(entry.name, readFileSync(join(mediaPath, entry.name)))
      }
    }
  }
  try {
    mkdirSync(dirname(articlePath), { recursive: true })
    writeFileSync(articlePath, "---\n" + stringify(frontmatter) + "---\n\n" + content, "utf8")
    if (assets.size) mkdirSync(mediaPath, { recursive: true })
    for (const [filename, data] of assets) writeFileSync(join(mediaPath, filename), data)
    for (const filename of oldAssets.keys()) {
      if (!assets.has(filename)) unlinkSync(join(mediaPath, filename))
    }

    const build = spawnSync(process.execPath, [join(root, "node_modules", "astro", "bin", "astro.mjs"), "build"],
      { cwd: root, stdio: "inherit", windowsHide: true,
        env: { ...process.env, ASTRO_TELEMETRY_DISABLED: "1" } })
    if (build.error) throw build.error
    if (build.status !== 0) throw new Error("Astro 构建失败")
  } catch (error) {
    if (oldArticle) writeFileSync(articlePath, oldArticle)
    else if (existsSync(articlePath)) unlinkSync(articlePath)
    for (const filename of assets.keys()) {
      if (!oldAssets.has(filename) && existsSync(join(mediaPath, filename))) unlinkSync(join(mediaPath, filename))
    }
    for (const [filename, data] of oldAssets) writeFileSync(join(mediaPath, filename), data)
    throw error
  }
  if (!local) {
    const trackedMedia = git(["ls-files", "--", media])
    const paths = assets.size || trackedMedia ? [article, media] : [article]
    git(["add", "-A", "--", ...paths])
    if (git(["diff", "--cached", "--name-only"])) git(["commit", "-m", "Publish " + title])
    git(["push", "origin", "main"])
  }
  console.log((local ? "本地构建完成 " : "已推送，等待 GitHub Pages 部署 ") +
    new URL(route + "/", config.site).href)
}

try {
  main()
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
