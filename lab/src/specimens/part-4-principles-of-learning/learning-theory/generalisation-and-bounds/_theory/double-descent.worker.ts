/**
 * The double-descent specimen's worker: one least-squares fit per feature count and repeat, off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { type DoubleDescentInput, doubleDescent } from './double-descent-study'

serveStage<DoubleDescentInput>(self, (input, progress) => doubleDescent(input, progress))
