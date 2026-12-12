/**
 * The site's session producer: `useSession(method, options, deps, { producer: sessionProducer })` runs the method in the session
 * worker (`session.worker.ts`), which knows every method a `*.methods.ts` module lists in `export const methods`.
 */

import { workerProducer } from 'omai-render/producer'

export const sessionProducer = workerProducer({
  createWorker: () => new Worker(new URL('./session.worker.ts', import.meta.url), { type: 'module' }),
})
