function splitFirstLine(children) {
  const title = []
  for (const [index, child] of children.entries()) {
    if (child.type === "element" && child.tagName === "br") {
      return { title, body: children.slice(index + 1) }
    }
    if (child.type === "text") {
      const newline = child.value.indexOf("\n")
      if (newline !== -1) {
        if (newline > 0) title.push({ type: "text", value: child.value.slice(0, newline) })
        const rest = child.value.slice(newline + 1)
        const body = children.slice(index + 1)
        if (rest) body.unshift({ type: "text", value: rest })
        return { title, body }
      }
    }
    title.push(child)
  }
  return { title, body: [] }
}

function foldCallout(node, context) {
  const paragraph = node.children.find(child => child.type !== "text" || child.value.trim())
  if (paragraph?.type !== "element" || paragraph.tagName !== "p") return
  const [first, ...other] = paragraph.children
  if (first?.type !== "text") return
  const marker = /^\[!([a-z0-9_-]+)\]([+-])(?=[ \t\n]|$)/i.exec(first.value)
  if (!marker || !context.source.startsWith(marker[0], paragraph.position?.start.offset)) return

  const remainder = first.value.slice(marker[0].length).replace(/^[ \t]+/, "")
  const { title, body } = splitFirstLine([{ type: "text", value: remainder }, ...other])
  const type = marker[1].toLowerCase()
  const fallback = { type: "text", value: type[0].toUpperCase() + type.slice(1) }

  context.setField(node, "tagName", "details")
  context.setProperty(node, "className", ["foldable-callout"])
  if (marker[2] === "+") context.setProperty(node, "open", true)
  context.insertBefore(paragraph, {
    type: "element",
    tagName: "summary",
    properties: {},
    children: title.some(child => child.type !== "text" || child.value.trim()) ? title : [fallback],
  })
  if (body.some(child => child.type !== "text" || child.value.trim())) {
    context.setField(paragraph, "children", body)
  } else {
    context.removeNode(paragraph)
  }
}

export const foldableCallouts = {
  name: "foldable-callouts",
  options: { position: true },
  element: { filter: ["blockquote"], visit: foldCallout },
}
