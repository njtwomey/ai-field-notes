/**
 * The data-valuation specimen's worker: answers a `workerStage` run with the valuation study (`valuation-study.ts`),
 * reporting the share of TMC permutations done as progress.
 */
import { serveStage } from 'omai-render/producer'
import { valuationStudy, type ValuationInput } from './valuation-study'

serveStage<ValuationInput>(self, (input, progress) => valuationStudy(input, progress))
