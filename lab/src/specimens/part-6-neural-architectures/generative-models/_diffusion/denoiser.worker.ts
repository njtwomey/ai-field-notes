/** The learned-denoiser figure's worker: one training run (`diffusion-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { denoiserRun, type DenoiserInput } from './diffusion-run'

serveStage<DenoiserInput>(self, (input, progress) => drain(denoiserRun(input), progress))
