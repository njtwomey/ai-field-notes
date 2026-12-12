/**
 * The site's session worker: serves omai-render's producer protocol (`workerProducer` on the page) for every method
 * listed by a `*.methods.ts` module (`export const methods = [myMethod]`). The registry is built when the worker
 * starts, so every such module is loaded eagerly; keep heavy one-shot work in `*.stage.ts` modules instead.
 *
 * Page side: `useSession(myMethod, { config, steps }, [config], { producer: sessionProducer })` with `sessionProducer` from
 * `@/workers/session`.
 */

import { type AnyMethod, methodRegistry, serveWorker } from 'omai-render/producer'

const modules = import.meta.glob<{ readonly methods?: readonly AnyMethod[] }>(
  ['../../../content/notes/**/*.methods.ts', '../**/*.methods.ts'],
  { eager: true },
)

serveWorker(methodRegistry(Object.values(modules).flatMap((m) => m.methods ?? [])))
