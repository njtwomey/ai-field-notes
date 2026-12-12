/** The decoding specimen's worker: trains the tiny GPT (`models.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { gptRun } from './models'

serveStage<{ steps: number; seed: number }>(self, (input, progress) => drain(gptRun(input), progress))
