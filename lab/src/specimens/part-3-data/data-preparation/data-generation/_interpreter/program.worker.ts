/** The dataset-from-code worker: answers a `workerStage` run with the program's result (./program.ts). */
import { serveStage } from 'omai-render/producer'
import { runProgram, type ProgramInput } from './program'

serveStage<ProgramInput>(self, (input) => runProgram(input))
