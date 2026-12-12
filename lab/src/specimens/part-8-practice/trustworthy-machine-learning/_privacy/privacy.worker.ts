/**
 * The differential-privacy specimens' worker: answers a `workerStage` run with the utility sweep, the releases at one ε,
 * the composition curves or the DP-SGD study (`privacy-study.ts`), off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import {
  composition,
  draws,
  sweep,
  trainStudy,
  type CompositionInput,
  type DpInput,
  type DrawsInput,
  type SweepInput,
} from './privacy-study'

serveStage<SweepInput | DrawsInput | CompositionInput | DpInput>(self, (input, progress) => {
  switch (input.kind) {
    case 'sweep':
      return sweep(input, progress)
    case 'draws':
      return draws(input)
    case 'composition':
      return composition(input)
    case 'train':
      return trainStudy(input, progress)
  }
})
