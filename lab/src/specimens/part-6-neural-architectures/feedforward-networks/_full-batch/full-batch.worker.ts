/** The full-batch showcase's worker: one comparison run (`full-batch-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { fullBatchRun, type FullBatchInput } from './full-batch-run'

serveStage<FullBatchInput>(self, (input, progress) => drain(fullBatchRun(input), progress))
