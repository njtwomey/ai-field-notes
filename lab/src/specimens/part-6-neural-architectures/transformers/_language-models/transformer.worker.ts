/** The transformer showcase's worker: draws the task's rows and trains the GPT (`gpt.ts`), with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { transformerRun, type TransformerRunInput } from './gpt'

serveStage<TransformerRunInput>(self, (input, progress) => drain(transformerRun(input), progress))
