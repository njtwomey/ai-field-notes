/**
 * The flattening cloud's run, in the site's stage worker: the whole simulation (`simulateCloud`) and the series the
 * figure plots from it, as plain arrays.
 */
import { simulateCloud, type CloudFrame, type CloudOptions } from './cloud'

/** The run and its series: time, energy per particle, |L|/|L₀|, axis ratio and the particles' x, y, z per frame. */
export type CloudRun = {
  frames: CloudFrame[]
  t: number[]
  energy: number[]
  L0: number
  lRatio: number[]
  axis: number[]
  pos: { x: number[]; y: number[]; z: number[] }[]
}

const norm = (v: readonly number[]) => Math.hypot(v[0], v[1], v[2])

/** Runs the cloud for the options and returns its frames and series. */
export function flatten(input: CloudOptions, progress: (fraction: number) => void): CloudRun {
  const frames = simulateCloud(input)
  progress(1)
  const n = input.n
  const L0 = norm(frames[0].angularMomentum)
  return {
    frames,
    t: frames.map((f) => f.time),
    energy: frames.map((f) => f.energy),
    L0,
    lRatio: frames.map((f) => norm(f.angularMomentum) / L0),
    axis: frames.map((f) => f.axisRatio),
    pos: frames.map((f) => {
      const x: number[] = []
      const y: number[] = []
      const z: number[] = []
      for (let i = 0; i < n; i++) {
        x.push(f.positions[3 * i])
        y.push(f.positions[3 * i + 1])
        z.push(f.positions[3 * i + 2])
      }
      return { x, y, z }
    }),
  }
}
