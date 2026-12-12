import { serveStage } from 'omai-render/producer'
import { runStudy, type StochasticJob } from './stochastic-study'

serveStage<StochasticJob>(self, (input, progress) => runStudy(input, progress))
