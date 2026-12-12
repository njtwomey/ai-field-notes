/**
 * The noise specimens' worker: answers a `workerStage` run with `noiseSimulation` (hundreds of logistic fits take
 * seconds, so they run off the page's thread).
 */
import { serveStage } from 'omai-render/producer'
import { type NoiseSimulationInput, noiseSimulation } from './noise-test'

serveStage<NoiseSimulationInput>(self, (input, progress) => noiseSimulation(input, progress))
