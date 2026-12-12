/** The quantisation study's worker: one study (`quantise-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { quantisationStudy, type QuantStudyInput } from './quantise-run'

serveStage<QuantStudyInput>(self, (input, progress) => drain(quantisationStudy(input), progress))
