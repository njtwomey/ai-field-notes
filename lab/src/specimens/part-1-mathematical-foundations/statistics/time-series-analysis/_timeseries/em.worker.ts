/**
 * The EM specimen's worker: answers a `workerStage` run with `emFit` (150 EM iterations take seconds, so they run off
 * the page's thread).
 */
import { serveStage } from 'omai-render/producer'
import { type EmFitInput, emFit } from './em-fit'

serveStage<EmFitInput>(self, (input, progress) => emFit(input, progress))
