/**
 * The Matchbox specimen's worker: builds the planted ratings of a seed and runs online Matchbox (`matchbox-model.ts`)
 * for a `workerStage`, with the share of updates done as progress.
 */
import { serveStage } from 'omai-render/producer'
import { matchboxRatings, matchboxRun, type MatchboxDataOptions, type MatchboxRunOptions } from './matchbox-model'

export interface MatchboxJob {
  data: MatchboxDataOptions
  seed: number
  options: MatchboxRunOptions
}

serveStage<MatchboxJob>(self, (job, progress) => {
  const run = matchboxRun(matchboxRatings(job.seed, job.data), job.options)
  for (;;) {
    const r = run.next()
    if (r.done) return r.value
    progress(r.value)
  }
})
