/** The quantisation-aware training specimen's worker: one run (`qat-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { qatRun, type QatRunInput } from './qat-run'

serveStage<QatRunInput>(self, (input, progress) => drain(qatRun(input), progress))
