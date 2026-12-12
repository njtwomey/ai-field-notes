/** The MLP specimen's worker: one training run (`mlp-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from './drain'
import { mlpRun, type MlpRunInput } from './mlp-run'

serveStage<MlpRunInput>(self, (input, progress) => drain(mlpRun(input), progress))
