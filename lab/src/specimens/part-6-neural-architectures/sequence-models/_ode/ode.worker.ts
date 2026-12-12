/** The neural ODE showcase's worker: one training run of `ode-run.ts` per job, its share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { showcaseRun } from './ode-run'
import type { Settings } from './settings'

serveStage<Settings>(self, (input, progress) => drain(showcaseRun(input), progress))
