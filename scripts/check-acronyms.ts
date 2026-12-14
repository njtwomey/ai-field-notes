/**
 * `make acronyms`: list acronyms that note prose uses without a glossary entry.
 *
 * The glossary links a term only if it has an entry, so an acronym with no entry is never highlighted. This scans
 * the prose of every note (frontmatter, imports, code, maths, JSX tags, headings and link URLs masked out) for words
 * of two or more capitals (digits allowed after the first letter, an optional plural "s"), and reports each one used
 * in at least `--min` notes (default 2) that matches no glossary `short`, `long` or alias and is not listed in
 * `content/glossary-ignore.yaml` (generic abbreviations such as URL or RGB, Roman numerals, words in capitals).
 *
 *   node scripts/check-acronyms.ts [--min 2] [--strict] [--json file]
 *
 * --strict exits 1 when anything is reported (for `make check` once the glossary covers the backlog).
 */
import fs from 'node:fs'
import path from 'node:path'
import yaml from 'yaml'

const ROOT = path.resolve(import.meta.dirname, '..')
const argv = process.argv.slice(2)
const flag = (name: string) => {
  const i = argv.indexOf(name)
  return i >= 0 ? argv[i + 1] : undefined
}
const min = Number(flag('--min') ?? 2)
const strict = argv.includes('--strict')
const jsonOut = flag('--json')

type Entry = { short?: string; long?: string; aliases?: string[] }
const glossary = yaml.parse(fs.readFileSync(path.join(ROOT, 'content/glossary.yaml'), 'utf8')) as Record<string, Entry>
const ignoreFile = path.join(ROOT, 'content/glossary-ignore.yaml')
const ignored = new Set(
  Object.keys((fs.existsSync(ignoreFile) ? yaml.parse(fs.readFileSync(ignoreFile, 'utf8')) : null) ?? {}),
)

/** Every capitalised token that appears in a glossary short form, long form, alias or key. */
const known = new Set<string>()
for (const [key, e] of Object.entries(glossary)) {
  for (const s of [key.toUpperCase(), e.short, e.long, ...(e.aliases ?? [])]) {
    if (!s) continue
    for (const w of String(s).split(/[^A-Za-z0-9]+/)) if (w) known.add(w.toUpperCase())
  }
}

/** Prose only: the same parts the build would never gloss are blanked. */
function prose(src: string): string {
  return src
    .replace(/^---\n[\s\S]*?\n---\n/, '')
    .replace(/^(import|export) .*$/gm, ' ')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/\$[^$\n]*\$/g, ' ')
    .replace(/`[^`\n]*`/g, ' ')
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, ' ')
    .replace(/<[^>]*>/g, ' ')
    .replace(/\]\([^)]*\)/g, ']')
    .replace(/^#{1,6} .*$/gm, ' ')
}

const notes: string[] = []
const walk = (dir: string) => {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name)
    if (e.isDirectory()) walk(p)
    else if (e.name === 'index.mdx') notes.push(p)
  }
}
walk(path.join(ROOT, 'content/notes'))

const uses = new Map<string, string[]>()
for (const file of notes) {
  const slug = path.basename(path.dirname(file))
  const seen = new Set<string>()
  for (const m of prose(fs.readFileSync(file, 'utf8')).matchAll(/\b([A-Z][A-Z0-9]{1,7})s?\b/g)) {
    const a = m[1] ?? ''
    if (!/[A-Z].*[A-Z]/.test(a) || seen.has(a)) continue
    seen.add(a)
    if (known.has(a) || ignored.has(a)) continue
    // A plural in the glossary (CNNs) or an acronym ending in S (IRLS) is matched either way.
    if (a.endsWith('S') && (known.has(a.slice(0, -1)) || ignored.has(a.slice(0, -1)))) continue
    uses.set(a, [...(uses.get(a) ?? []), slug])
  }
}

const report = [...uses]
  .filter(([, slugs]) => slugs.length >= min)
  .sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0]))
for (const [a, slugs] of report) {
  console.log(
    `${a.padEnd(9)} ${String(slugs.length).padStart(3)}  ${slugs.slice(0, 4).join(', ')}${slugs.length > 4 ? ', …' : ''}`,
  )
}
console.log(`\n${report.length} acronyms in ≥ ${min} notes have no glossary entry (${ignored.size} ignored)`)
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(Object.fromEntries(report), null, 1))
if (strict && report.length > 0) process.exit(1)
