/** The JEM showcase's worker: one training run (`jem-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { jemRun, type JemInput } from './jem-run'

serveStage<JemInput>(self, (input, progress) => drain(jemRun(input), progress))
