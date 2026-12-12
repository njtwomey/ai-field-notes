/**
 * The anomaly showcase's worker: answers a `workerStage` run with one detector's scores of the points and the grid, or
 * with every detector's AUROC and average precision (several detectors at once take a second or two, so they run off
 * the page's thread).
 */
import { serveStage } from 'omai-render/producer'
import { anomalyScores, compareDetectors, type DetectorKind, type DetectorOptions, type Rows } from './detectors'

export type AnomalyTask =
  | { task: 'scores'; kind: DetectorKind; x: Rows; grid: Rows; options: DetectorOptions }
  | { task: 'compare'; x: Rows; y: number[]; options: DetectorOptions }

serveStage<AnomalyTask>(self, (input, progress) => {
  if (input.task === 'scores') return anomalyScores(input.kind, input.x, input.grid, input.options)
  const run = compareDetectors(input.x, input.y, input.options)
  for (;;) {
    const r = run.next()
    if (r.done) return r.value
    progress(r.value)
  }
})
