/**
 * `make own-acronyms`: give an acronym its glossary hover inside the note about it.
 *
 * The link tool (`make links`) never glosses an entry inside its own note, because the note defines the term. An
 * acronym still reads better with its hover there: "**Highest posterior density** (HPD)" should explain HPD on hover
 * like every other note does. For each glossary entry of kind `acronym` with a `note`, this finds the note's first
 * bare use of the entry's short form in prose (not in frontmatter, headings, maths, code, JSX tags, link text or a
 * bold span) and, if the note has no `<Gloss name="key">` yet, replaces it with `<Gloss name="key" form="short" />`
 * (short form, so the note's own definition is not repeated as "Long Form (SHORT)").
 *
 *   node scripts/gloss-own-acronyms.ts [--apply] [--json file]
 *
 * Without --apply it lists what it would change.
 */
import fs from 'node:fs'
import path from 'node:path'
import yaml from 'yaml'

const ROOT = path.resolve(import.meta.dirname, '..')
const argv = process.argv.slice(2)
const apply = argv.includes('--apply')
const jsonOut = argv.includes('--json') ? argv[argv.indexOf('--json') + 1] : undefined

type Entry = { short?: string; long: string; kind: string; note?: string }
const glossary = yaml.parse(fs.readFileSync(path.join(ROOT, 'content/glossary.yaml'), 'utf8')) as Record<string, Entry>

const notes = new Map<string, string>()
const walk = (dir: string) => {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name)
    if (e.isDirectory()) walk(p)
    else if (e.name === 'index.mdx') notes.set(path.basename(dir), p)
  }
}
walk(path.join(ROOT, 'content/notes'))

/** Character ranges of the note where a gloss must not go. */
function blocked(src: string): Array<[number, number]> {
  const out: Array<[number, number]> = []
  const add = (re: RegExp) => {
    for (const m of src.matchAll(re)) out.push([m.index, m.index + m[0].length])
  }
  add(/^---\n[\s\S]*?\n---\n/g)
  add(/^(import|export) .*$/gm)
  add(/^#{1,6} .*$/gm)
  add(/```[\s\S]*?```/g)
  add(/\$\$[\s\S]*?\$\$/g)
  add(/\$[^$\n]*\$/g)
  add(/`[^`\n]*`/g)
  add(/\{\/\*[\s\S]*?\*\/\}/g)
  add(/<[^>]*>/g)
  add(/<(NoteLink|Gloss|Cite|a)\b[^>]*>[\s\S]*?<\/\1>/g)
  add(/\[[^\]\n]*\]\([^)]*\)/g)
  add(/\*\*[^*\n]+\*\*/g)
  // JSX attribute strings that span lines (captions passed to components).
  add(/\w+=\{`[\s\S]*?`\}/g)
  add(/\w+="[^"]*"/g)
  return out
}

const changes: Array<{ key: string; slug: string; line: number; sentence: string }> = []
const edits = new Map<string, string>()
for (const [key, e] of Object.entries(glossary)) {
  if (e.kind !== 'acronym' || !e.note || !e.short) continue
  const file = notes.get(e.note)
  if (!file) continue
  const src = edits.get(file) ?? fs.readFileSync(file, 'utf8')
  if (src.includes(`<Gloss name="${key}"`)) continue
  const ranges = blocked(src)
  const short = e.short.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const re = new RegExp(`(?<![\\w-])${short}(?![\\w-])`, 'g')
  for (const m of src.matchAll(re)) {
    const at = m.index
    if (ranges.some(([a, b]) => at >= a && at < b)) continue
    const tag = `<Gloss name="${key}" form="short" />`
    edits.set(file, src.slice(0, at) + tag + src.slice(at + m[0].length))
    const line = src.slice(0, at).split('\n').length
    changes.push({ key, slug: e.note, line, sentence: src.split('\n')[line - 1]?.trim().slice(0, 160) ?? '' })
    break
  }
}

for (const c of changes) console.log(`${c.slug}:${c.line}  ${c.key}  ${c.sentence}`)
console.log(`\n${changes.length} acronyms ${apply ? 'glossed' : 'to gloss'} in their own notes`)
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(changes, null, 1))
if (apply) for (const [file, src] of edits) fs.writeFileSync(file, src)
