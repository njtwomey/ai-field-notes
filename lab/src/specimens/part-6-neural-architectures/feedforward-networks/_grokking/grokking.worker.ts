/** The grokking showcase's worker: one training run (`grokking-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { grokkingRun, type GrokkingInput } from './grokking-run'

serveStage<GrokkingInput>(self, (input, progress) => drain(grokkingRun(input), progress))
