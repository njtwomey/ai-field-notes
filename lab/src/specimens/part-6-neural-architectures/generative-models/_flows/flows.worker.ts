/** The RealNVP showcase's worker: one training run (`realnvp-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { realNvpRun, type RealNvpInput } from './realnvp-run'

serveStage<RealNvpInput>(self, (input, progress) => drain(realNvpRun(input), progress))
