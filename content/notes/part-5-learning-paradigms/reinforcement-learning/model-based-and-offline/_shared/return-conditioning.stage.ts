/**
 * The decision transformer figure's run, in the site's stage worker. Episodes in an open 5 by 5 room (start bottom
 * left, goal top right, −1 per step, at most 20 steps) are collected by ε-greedy versions of the optimal policy, with
 * each episode's ε drawn uniformly from [0, 1], so returns spread from −8 (the shortest path) to −20 (time out).
 * A return-conditioned policy, RvS (omai `behaviourCloning` on the one-hot state and the scaled return-to-go), is
 * trained on them and then asked for a range of target returns. The engine's `decisionTransformer` reads the same data
 * as sequences but needs several seconds to train even when small, too long for a figure.
 */
import { behaviourCloning, collectDataset } from 'omai-engine/agents'
import { makeGridWorld } from 'omai-engine/environments'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mdpFromEnv, timeLimit, valueIteration, type Transition } from 'omai-engine/rl'
import { box, discrete } from 'omai-engine/space'

export const ROOM = ['....G', '.....', '.....', '.....', 'S....']
const N_STATES = 25
const START = 20
const GOAL = 4
export const HORIZON = 20
/** Returns-to-go are divided by this before the network sees them. */
const SCALE = 20
export const TARGETS = Array.from({ length: 17 }, (_, i) => -20 + i)

const BASE = makeGridWorld({ map: ROOM, stepReward: -1, goalReward: -1, slip: 0 })
const ENV = timeLimit(BASE, HORIZON)
const OPTIMAL = valueIteration(mdpFromEnv(BASE, 0.95)).policy as readonly number[]

export interface ConditioningInput {
  readonly episodes: number
  readonly steps: number
  readonly seed: number
}

export interface ConditioningResult {
  readonly input: ConditioningInput
  /** The return of every episode in the data. */
  readonly returns: number[]
  /** Each target return and the return the conditioned policy achieves when asked for it. */
  readonly targets: number[]
  readonly achieved: number[]
}

/** One episode of the ε-greedy optimal policy. */
function episode(epsilon: number, seed: number, i: number): Transition<number, number>[] {
  const policy = (s: number, k: ReturnType<typeof keyFromPath>) => {
    const [u = 0, v = 0] = new Generator(k).uniform([2]).data
    return u < epsilon ? Math.min(3, Math.floor(v * 4)) : (OPTIMAL[s] ?? 0)
  }
  return collectDataset(ENV, policy, { episodes: 1, key: keyFromPath(seed, 3, i) })
}

/** The deterministic move of the open room. */
function move(s: number, a: number): number {
  const r = Math.floor(s / 5)
  const c = s % 5
  if (a === 0) return r > 0 ? s - 5 : s
  if (a === 1) return c < 4 ? s + 1 : s
  if (a === 2) return r < 4 ? s + 5 : s
  return c > 0 ? s - 1 : s
}

const features = (s: number, rtg: number) => {
  const x = new Array<number>(N_STATES + 1).fill(0)
  x[s] = 1
  x[N_STATES] = rtg / SCALE
  return x
}

export function conditioningStudy(input: ConditioningInput, progress: (fraction: number) => void): ConditioningResult {
  const { episodes, steps, seed } = input
  const kept: Transition<number, number>[][] = []
  const returns: number[] = []
  const eps = new Generator(keyFromPath(seed, 1)).uniform([episodes]).data
  for (let i = 0; i < episodes; i++) {
    const ep = episode(eps[i] ?? 1, seed, i)
    kept.push(ep)
    returns.push(ep.reduce((acc, t) => acc + t.reward, 0))
  }
  progress(0.1)
  // RvS: the observation is (one-hot state, return-to-go / 20); the action is the label.
  const data: Transition<number[], number>[] = []
  for (const ep of kept) {
    let rtg = ep.reduce((acc, t) => acc + t.reward, 0)
    for (const t of ep) {
      data.push({
        ...t,
        observation: features(t.observation, rtg),
        nextObservation: features(t.nextObservation, rtg - t.reward),
      })
      rtg -= t.reward
    }
  }
  const spaces = { observationSpace: box(-2, 2, [N_STATES + 1]), actionSpace: discrete(4) }
  const fitted = behaviourCloning<number[], number>(spaces, data, {
    hidden: [32, 32],
    steps,
    batchSize: 64,
    learningRate: 3e-3,
    seed,
  })
  progress(0.9)
  const achieved: number[] = []
  for (const g of TARGETS) {
    let s = START
    let rtg = g
    let ret = 0
    for (let t = 0; t < HORIZON && s !== GOAL; t++) {
      s = move(s, fitted.policy(features(s, rtg), keyFromPath(seed, 5, t)))
      ret -= 1
      rtg += 1
    }
    achieved.push(ret)
  }
  progress(1)
  return { input, returns, targets: TARGETS, achieved }
}
