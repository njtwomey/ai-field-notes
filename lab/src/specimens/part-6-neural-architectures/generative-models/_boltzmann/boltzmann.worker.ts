/** The Boltzmann showcases' worker: one RBM or DBN run (`boltzmann-run.ts`) per job, with the share done as progress. */
import { serveStage } from 'omai-render/producer'
import { drain } from '../../_shared/drain'
import { dbnRun, rbmRun, type DbnInput, type DbnRun, type RbmInput, type RbmRun } from './boltzmann-run'

serveStage<RbmInput | DbnInput>(self, (input, progress) =>
  drain<RbmRun | DbnRun>(input.kind === 'rbm' ? rbmRun(input) : dbnRun(input), progress),
)
