/** The mixture density showcases' worker: one training run (`mdn-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { mdnRun, type MdnRunInput } from './mdn-run'

serveStage<MdnRunInput>(self, (input, progress) => drain(mdnRun(input), progress))
