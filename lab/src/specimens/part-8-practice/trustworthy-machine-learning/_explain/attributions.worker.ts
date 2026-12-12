/**
 * The attribution specimens' worker: answers a `workerStage` run with the deletion or insertion areas averaged over
 * test inputs, or with the sanity checks (`attributions-study.ts`), off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { deletion, sanity, type DeletionInput, type SanityInput } from './attributions-study'

serveStage<DeletionInput | SanityInput>(self, (input, progress) =>
  input.job === 'deletion' ? deletion(input, progress) : sanity(input, progress),
)
