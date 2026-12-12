import { flowStudy, type FlowInput, type FlowStudy } from './gradient-flow-run'

/** Train the deep networks of a gradient-flow study in the stage worker. */
export function study(input: FlowInput, progress: (fraction: number) => void): FlowStudy {
  return flowStudy(input, progress)
}
