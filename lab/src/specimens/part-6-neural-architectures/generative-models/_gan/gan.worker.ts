/** The GAN showcase's worker: one training run (`gan-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { ganRun, type GanInput } from './gan-run'

serveStage<GanInput>(self, (input, progress) => drain(ganRun(input), progress))
