/** The hyphenation taggers' worker: answers a `workerStage` run with both taggers' training run (./tagger.ts). */
import { serveStage } from 'omai-render/producer'
import { taggerRun, type TaggerSettings } from './tagger'

serveStage<TaggerSettings>(self, (input, progress) => taggerRun(input, progress))
