/**
 * The learner-model specimens' worker: a comparison of IRT, the linear KTM and IRT-ZILM (a few hundred L-BFGS steps
 * each, about two seconds at 300 students), or a sweep of it over the zero-inflation rate, off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { learnerRun, learnerSweep, type LearnerJob } from './learner-study'

serveStage<LearnerJob>(self, (input, progress) =>
  input.kind === 'run' ? learnerRun(input, progress) : learnerSweep(input, progress),
)
