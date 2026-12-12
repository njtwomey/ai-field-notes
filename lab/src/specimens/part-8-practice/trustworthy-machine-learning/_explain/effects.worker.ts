/**
 * The global-effects specimens' worker: answers a `workerStage` run with the partial dependence / ALE study or the
 * functional ANOVA study (`effects-study.ts`), fitting the model inside, off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { anovaStudy, pdStudy, type AnovaInput, type PdInput } from './effects-study'

serveStage<PdInput | AnovaInput>(self, (input, progress) =>
  input.kind === 'pd' ? pdStudy(input, progress) : anovaStudy(input, progress),
)
