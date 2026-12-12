/**
 * The system-identification specimen's worker: answers a `workerStage` run with `identify` (ARMAX by the
 * prediction-error method takes from a fraction of a second to many seconds with the order and the sample count).
 */
import { serveStage } from 'omai-render/producer'
import { type IdInput, identify } from './identification-fit'

serveStage<IdInput>(self, (input, progress) => identify(input, progress))
