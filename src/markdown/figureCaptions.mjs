import { hastToHtml, htmlToHast } from "satteri"

const figureNumber = /^(?:图\s*[0-9一二三四五六七八九十]+|fig(?:ure|\.)\s*\d+)(?=[\s:：.．、]|$)/i
const whitespace = node => node?.type === "text" && !node.value.trim()

function useNumberedCaption(paragraph, context) {
  const [emphasis] = paragraph.children
  if (paragraph.children.length !== 1 || emphasis?.tagName !== "em") return
  const captionText = context.textContent(paragraph).trimStart()
  if (!figureNumber.test(captionText)) return

  const siblings = context.parent(paragraph).children
  let index = context.indexOf(paragraph) - 1
  while (whitespace(siblings[index])) index--
  const previous = siblings[index]
  if (previous?.type !== "raw" || !/^\s*<(?:figure|details)\b/i.test(previous.value)) return

  const [block, ...other] = htmlToHast(previous.value, { fragment: true }).children
    .filter(node => !whitespace(node))
  if (other.length || block?.type !== "element") return
  const figures = block.tagName === "details"
    ? block.children.filter(node => node.tagName === "figure")
    : [block]
  const [figure] = figures
  if (figures.length !== 1 || figure.tagName !== "figure") return
  const image = figure.children.find(node => node.tagName === "img")
  if (!image) return

  const existing = figure.children.find(node => node.tagName === "figcaption")
  const caption = existing ?? { type: "element", tagName: "figcaption", properties: {}, children: [] }
  const [text] = caption.children
  const duplicate = caption.children.length === 1 && text.type === "text" &&
    (text.value === image.properties.alt || text.value === captionText)

  if (!duplicate && caption.children.length) {
    caption.children.push({ type: "element", tagName: "br", properties: {}, children: [] })
  } else {
    caption.children = []
  }
  caption.children.push(...emphasis.children)
  if (!existing) figure.children.push(caption)

  // Keep the deployed media URLs out of Astro's Markdown image pipeline.
  context.replaceNode(previous, { type: "raw", value: hastToHtml(block) })
  context.removeNode(paragraph)
}

export const figureCaptions = {
  name: "figure-captions",
  element: { filter: ["p"], visit: useNumberedCaption },
}
