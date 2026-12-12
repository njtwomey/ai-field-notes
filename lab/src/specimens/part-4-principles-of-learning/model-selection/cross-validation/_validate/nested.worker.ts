/**
 * The nested cross-validation specimen's worker: each replicate is a 5 × 5 nested grid search (hundreds of ridge fits),
 * so the replicates run off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { type NestedInput, nestedStudy } from './nested-study'

serveStage<NestedInput>(self, (input, progress) => nestedStudy(input, progress))
