/** The SVFM efficiency page's worker: one NFE study of `svfm-run.ts` per job, its share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { nfeJob, type NfeJob } from './svfm-run'

serveStage<NfeJob>(self, (input, progress) => drain(nfeJob(input), progress))
