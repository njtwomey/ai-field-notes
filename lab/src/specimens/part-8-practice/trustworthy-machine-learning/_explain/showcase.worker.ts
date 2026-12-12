/**
 * The explanation showcase's worker: answers a `workerStage` run by fitting the trees, or with KernelSHAP's
 * convergence study or the global view (`showcase-study.ts`), off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import {
  convergence,
  fitTrees,
  globalView,
  type ConvergenceInput,
  type FitInput,
  type GlobalInput,
} from './showcase-study'

serveStage<FitInput | ConvergenceInput | GlobalInput>(self, (input, progress) => {
  switch (input.kind) {
    case 'fit':
      return fitTrees(input)
    case 'convergence':
      return convergence(input, progress)
    case 'global':
      return globalView(input, progress)
  }
})
