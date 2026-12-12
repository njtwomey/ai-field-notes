import { serveStage } from 'omai-render/producer'
import { dtmRun, type DtmInput } from './dtm'

serveStage<DtmInput>(self, (input, progress) => dtmRun(input, progress))
