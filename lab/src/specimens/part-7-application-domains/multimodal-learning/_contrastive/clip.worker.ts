/**
 * The tiny CLIP's worker: builds the paired shapes of a seed and runs a training run or the ablation (`clip.ts`) for a
 * `workerStage`, with the share done as progress.
 */
import { serveStage } from 'omai-render/producer'
import { clipAblation, clipData, clipRun, type ClipJob } from './clip'

serveStage<ClipJob>(self, (job, progress) => {
  const { train, test } = clipData(job.seed, job.knobs)
  function drain<R>(g: Generator<number, R>): R {
    for (;;) {
      const r = g.next()
      if (r.done) return r.value
      progress(r.value)
    }
  }
  return job.kind === 'run' ? drain(clipRun(train, test, job.options)) : drain(clipAblation(train, test, job.options))
})
