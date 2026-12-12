/** The autoencoder showcase's worker: one training run (`autoencoder-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { autoencoderRun, type AutoencoderInput } from './autoencoder-run'

serveStage<AutoencoderInput>(self, (input, progress) => drain(autoencoderRun(input), progress))
