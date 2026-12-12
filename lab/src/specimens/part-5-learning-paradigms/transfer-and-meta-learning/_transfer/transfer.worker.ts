/**
 * The transfer page's worker: domain adaptation, continual learning and MAML runs (`runs.ts`), answered for a
 * `workerStage` with the share of training done as progress.
 */
import { serveStage } from 'omai-render/producer'
import {
  continualRun,
  domainAdaptationRun,
  mamlRun,
  type AdaptationMethod,
  type ContinualMethod,
  type Shift,
} from './runs'

export type TransferTask =
  | {
      task: 'adaptation'
      shift: Shift
      amount: number
      seed: number
      method: AdaptationMethod
      lambda: number
      steps: number
    }
  | { task: 'continual'; tasks: number; method: ContinualMethod; lambda: number; memory: number; seed: number }
  | { task: 'maml'; order: 'first' | 'second'; innerRate: number; steps: number; seed: number }

function drain<R>(g: Generator<number, R>, progress: (f: number) => void): R {
  for (;;) {
    const r = g.next()
    if (r.done) return r.value
    progress(r.value)
  }
}

serveStage<TransferTask>(self, (input, progress) => {
  switch (input.task) {
    case 'adaptation':
      return drain(domainAdaptationRun(input), progress)
    case 'continual':
      return drain(continualRun(input), progress)
    case 'maml':
      return drain(mamlRun(input), progress)
  }
})
