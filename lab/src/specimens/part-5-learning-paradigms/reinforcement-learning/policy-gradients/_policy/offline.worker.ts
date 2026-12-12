/**
 * The offline-RL figure's worker: logs the behaviour policy and trains CQL and offline DQN on the log
 * (./offline-run.ts `offlineComparison`).
 */
import { serveStage } from 'omai-render/producer'
import { offlineComparison, type OfflineSettings } from './offline-run'

serveStage<OfflineSettings>(self, (input, progress) => offlineComparison(input, progress))
