/**
 * The GAM showcases' worker: answers a `workerStage` run with `runTask` (λ by REML or GCV, every fitter's iterations,
 * criterion profiles and LAWS take seconds, so they run off the page's thread).
 */
import { serveStage } from 'omai-render/producer'
import { runTask, type ShowcaseTask } from './showcase-fit'

serveStage<ShowcaseTask>(self, (input, progress) => runTask(input, progress))
