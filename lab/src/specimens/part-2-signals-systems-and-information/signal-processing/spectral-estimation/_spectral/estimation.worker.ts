/**
 * The spectral-estimation specimen's worker: answers a `workerStage` run with the bias–variance `sweep` (twelve
 * realisations at each setting of the smoothing knob take up to several seconds for adaptive multitaper).
 */
import { serveStage } from 'omai-render/producer'
import { type SweepInput, sweep } from './estimation-study'

serveStage<SweepInput>(self, (input, progress) => sweep(input, progress))
