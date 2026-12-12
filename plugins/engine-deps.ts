import fs from 'node:fs'
import path from 'node:path'

/** The engine packages. They export `./*` patterns, so their entries are the folders of `dist` that have an `index.js`. */
const ENGINE = ['omai-engine', 'omai-render'] as const

/**
 * Every JavaScript entry of the installed engine packages (`omai-engine/optim`, `omai-render/charts`, …), for Vite's
 * `optimizeDeps.include`.
 *
 * Pre-bundling them all at start-up does two things. Vite bundles them in one run with shared chunks, so a registry
 * inside the engine is one module however many entries a page imports. And no page discovers a new entry later, which
 * would make Vite re-optimise and reload the page mid-load. Folders starting with `_` are private and left out.
 */
export function engineDeps(root: string): string[] {
  return ENGINE.flatMap((pkg) => entriesOf(root, pkg))
}

function entriesOf(root: string, pkg: string): string[] {
  const dir = path.join(root, 'node_modules', pkg)
  const exports = (
    JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf8')) as {
      exports: Record<string, { import?: string } | string>
    }
  ).exports
  const out: string[] = '.' in exports ? [pkg] : []
  const star = exports['./*']
  const target = typeof star === 'object' ? star.import : undefined
  if (!target) return out
  const [prefix, suffix] = target.split('*') as [string, string]
  const base = path.join(dir, prefix)
  const walk = (at: string, rel: string) => {
    for (const e of fs.readdirSync(at, { withFileTypes: true })) {
      if (!e.isDirectory() || e.name.startsWith('_')) continue
      const sub = rel ? `${rel}/${e.name}` : e.name
      if (fs.existsSync(path.join(base, sub + suffix))) out.push(`${pkg}/${sub}`)
      walk(path.join(at, e.name), sub)
    }
  }
  walk(base, '')
  return out
}
