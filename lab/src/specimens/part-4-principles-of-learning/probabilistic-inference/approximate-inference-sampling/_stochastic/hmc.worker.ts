/**
 * The HMC specimens' worker: answers a `workerStage` run with the trajectories of forty HMC transitions or the
 * three-sampler comparison (`hmc-study.ts`), off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { compare, trajectories, type CompareInput, type TrajectoryInput } from './hmc-study'

serveStage<TrajectoryInput | CompareInput>(self, (input, progress) =>
  input.kind === 'trajectories' ? trajectories(input) : compare(input, progress),
)
