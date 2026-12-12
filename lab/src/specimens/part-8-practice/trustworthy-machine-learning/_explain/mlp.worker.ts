/**
 * The explanation pages' worker: trains a small MLP (`trainMlp` in `network.ts`) for a `workerStage`, with the share
 * of Adam steps done as progress.
 */
import { serveStage } from 'omai-render/producer'
import { trainMlp, type MlpRun, type MlpSetup } from './network'

serveStage<MlpSetup>(self, (setup, progress) => {
  const run = trainMlp(setup)
  for (;;) {
    const r = run.next()
    if (r.done) return r.value satisfies MlpRun
    progress(r.value)
  }
})
