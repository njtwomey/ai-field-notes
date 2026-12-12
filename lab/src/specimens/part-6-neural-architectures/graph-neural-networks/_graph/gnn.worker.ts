/**
 * The graph network specimen's worker: trains the two-layer GNN off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { type GnnInput, gnnRun } from './gnn-study'

serveStage<GnnInput>(self, (input, progress) => gnnRun(input, progress))
