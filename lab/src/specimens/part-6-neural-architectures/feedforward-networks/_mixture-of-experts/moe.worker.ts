/** The mixture-of-experts showcase's worker: trains the mixture (`moe-run.ts`), with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { moeRun, type MoeRunInput } from './moe-run'

serveStage<MoeRunInput>(self, (input, progress) => drain(moeRun(input), progress))
