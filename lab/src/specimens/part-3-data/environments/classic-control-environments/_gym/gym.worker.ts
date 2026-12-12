/**
 * The gym trainers' worker: trains a setup with omai `trainingAlgorithm` (./gym-run.ts `trainGym`) and returns the
 * recorded episodes, scalars and policy snapshots.
 */
import { serveStage } from 'omai-render/producer'
import { trainGym, type GymRunInput } from './gym-run'

serveStage<GymRunInput>(self, (input, progress) => trainGym(input, progress))
