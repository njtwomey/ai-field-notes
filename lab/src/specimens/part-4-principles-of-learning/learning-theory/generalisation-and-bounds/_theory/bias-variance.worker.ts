/**
 * The bias–variance specimen's worker: the sweep across complexity (up to 13 models fitted to 200 training sets each)
 * runs off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { type SweepInput, sweepStudy } from './bias-variance-study'

serveStage<SweepInput>(self, (input, progress) => sweepStudy(input, progress))
