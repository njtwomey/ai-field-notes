/** The SVFM pages' training worker: one run of `svfm-run.ts` per job, its share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { svfmJob, type SvfmJob } from './svfm-run'

serveStage<SvfmJob>(self, (input, progress) => drain(svfmJob(input), progress))
