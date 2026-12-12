/**
 * The site's stage worker, worker side (see `stage.ts`): answers a `workerStage` run by loading the `*.stage.ts`
 * module the request names and calling its exported function with the input and a progress callback. Modules are
 * loaded lazily, so a run only evaluates the module it needs (and what that module imports from omai-engine).
 */

import { serveStage } from 'omai-render/producer'
import type { StageRequest } from './stage'

type StageFunction = (input: unknown, progress: (fraction: number) => void) => unknown

const modules = import.meta.glob<Record<string, unknown>>(['../../../content/notes/**/*.stage.ts', '../**/*.stage.ts'])

function load(module: string): () => Promise<Record<string, unknown>> {
  const suffix = `/${module}.stage.ts`
  const hits = Object.keys(modules).filter((path) => path.endsWith(suffix))
  if (hits.length === 0) throw new Error(`stage worker: no module ends with ${suffix}`)
  if (hits.length > 1) throw new Error(`stage worker: ${module} matches ${hits.length} modules: ${hits.join(', ')}`)
  return modules[hits[0]]
}

serveStage<StageRequest>(self, async ({ module, fn, input }, progress) => {
  const exports = await load(module)()
  const run = exports[fn]
  if (typeof run !== 'function') throw new Error(`stage worker: ${module}.stage.ts has no function ${fn}`)
  return (run as StageFunction)(input, progress)
})
