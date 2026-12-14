import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { rastrigin, type TestFunction } from 'omai-engine/datasets'
import { cmaesAlgorithm } from 'omai-engine/optim'
import { add, log10, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Surface = { x: number[]; y: number[]; z: number[][] }
type Vec = [number, number]

/** log₁₀(1 + f) on an n × n grid over the function's search box, from one batched call of the test function. */
function surfaceOf(fn: TestFunction, n = 90): Surface {
  const [[x0, x1], [y0, y1]] = fn.bounds
  const x = Array.from({ length: n }, (_, i) => x0 + ((x1 - x0) * i) / (n - 1))
  const y = Array.from({ length: n }, (_, i) => y0 + ((y1 - y0) * i) / (n - 1))
  const points = y.flatMap((yi) => x.map((xj) => [xj, yi]))
  const values = toFlat(log10(add(1, fn.f(tensor(points)))))
  const z = y.map((_, i) => values.slice(i * n, (i + 1) * n))
  return { x, y, z }
}

const clip = (v: number, [lo, hi]: Vec) => Math.min(Math.max(v, lo), hi)
const ends = (axis: number[]): Vec => [axis[0], axis[axis.length - 1]]

const RASTRIGIN = rastrigin()
const GENERATIONS = 120
const FLOOR = 1e-12

type Generation = { mean: Vec; best: number; sigma: number; population: Vec[] }

/**
 * The engine's CMA-ES from (3, 3) with 12 offspring per generation. Its state keeps the mean, the step size and the
 * best value but not the offspring, so the objective records every point it is asked to evaluate: the points evaluated
 * while the run moves from one state to the next are that generation's population (the first state's one evaluation
 * is the start itself).
 */
function runCmaEs(sigma: number, seed: number): Generation[] {
  const evaluated: Vec[] = []
  const f = (x: Value) => {
    const [a, b] = toFlat(x)
    evaluated.push([a, b])
    return RASTRIGIN.f(x)
  }
  const alg = cmaesAlgorithm((x) => f(x as Value), [3, 3], { sigma0: sigma, popSize: 12 })
  const out: Generation[] = []
  let seen = 0
  for (const { t, state } of iterate(alg, { maxSteps: GENERATIONS, seed })) {
    out.push({
      mean: [state.mean[0], state.mean[1]],
      best: state.value,
      sigma: state.sigma,
      population: t === 0 ? [] : evaluated.slice(seen),
    })
    seen = evaluated.length
  }
  return out
}

export function CmaEsExplorer() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ sigma: 2.0, seed: 1 })

  const landscape = useMemo(() => {
    const s = surfaceOf(RASTRIGIN, 100)
    return {
      xBox: ends(s.x),
      yBox: ends(s.y),
      layer: heatmap(s.z, { x: s.x, y: s.y, ramp: palette.sequential, label: '$\\log_{10}(1 + f)$' }),
    }
  }, [])
  const run = useMemo(() => runCmaEs(state.sigma, state.seed), [state.sigma, state.seed])

  const totalSteps = run.length
  const playback = usePlayback(totalSteps, { fps: 60 })
  const { pause, seek } = playback

  // A new run (sigma or seed changed) opens at generation 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const currentStep = Math.min(playback.frame, totalSteps - 1)
  const current = run[currentStep]

  const { xBox, yBox } = landscape

  const buildSearch = useCallback(
    (fig: Figure) => {
      const soFar = run.slice(0, currentStep + 1)
      return cartesian(
        [
          landscape.layer,
          points([{ name: 'global minimum (0, 0)', x: [0], y: [0], colour: tokens.fg, size: 8 }]),
          lines([
            {
              name: 'mean path',
              x: soFar.map((g) => clip(g.mean[0], xBox)),
              y: soFar.map((g) => clip(g.mean[1], yBox)),
              colour: tokens.tab1,
              markers: true,
            },
          ]),
          points([
            {
              name: 'population samples',
              x: current.population.map((p) => clip(p[0], xBox)),
              y: current.population.map((p) => clip(p[1], yBox)),
              colour: tokens.tab2,
              size: 6,
            },
            {
              name: 'current mean',
              x: [clip(current.mean[0], xBox)],
              y: [clip(current.mean[1], yBox)],
              colour: tokens.tab1,
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Search distribution & population',
          aspect: 'equal',
          x: { label: 'x₀', limits: xBox },
          y: { label: 'x₁', limits: yBox },
        },
      )
    },
    [landscape, run, current, currentStep, tokens],
  )

  const buildBest = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'best f(x)',
              x: run.map((_, k) => k),
              y: run.map((g) => Math.max(g.best, FLOOR)),
              colour: tokens.tab0,
            },
          ]),
          points([
            { name: 'current', x: [currentStep], y: [Math.max(current.best, FLOOR)], colour: tokens.fg, size: 7 },
          ]),
        ],
        {
          figure: fig,
          title: 'Best $f(x)$ over generations',
          x: { label: 'generation', limits: [0, Math.max(1, totalSteps - 1)] },
          y: { label: 'best f(x) (log scale)', scale: 'log', limits: [FLOOR, 1e2] },
        },
      ),
    [run, current, currentStep, totalSteps, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="CMA-ES on the multimodal Rastrigin function"
      purpose="Simulate covariance matrix adaptation evolution strategies on a multimodal landscape with adaptive search distributions."
      caption="Left: the Rastrigin landscape with its lattice of local minima, the current population (green dots) drawn from $\mathcal{N}(m, \sigma^2 C)$ and the path of the mean (orange). CMA-ES moves the mean along successful steps and adapts the covariance $C$ and step size $\sigma$. Press play to step through the generations. Right: the best objective value found so far against the generation. With the default initial $\sigma = 2$ the search steps over the basins between the start $(3, 3)$ and the origin and ends at the global minimum $(0, 0)$ or in a basin next to it, depending on the seed (seed 1 ends at $(0, -1)$); with $\sigma = 0.3$ it stays in the local minimum at $(3, 3)$."
      playback={playback}
      controls={
        <>
          <NumberField
            label="Initial step size σ"
            value={state.sigma}
            onChange={(sigma) => set({ sigma })}
            min={0.2}
            max={3.5}
            step={0.1}
          />
          <NumberField
            label="Seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `generation ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'generation', value: `${currentStep} / ${totalSteps - 1}` },
        { label: 'best f', value: formatNumber(current.best) },
        { label: 'current σ', value: formatNumber(current.sigma) },
        { label: 'mean position', value: `(${formatNumber(current.mean[0])}, ${formatNumber(current.mean[1])})` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1} build={buildSearch} />
        <ResponsiveChart aspect={1} build={buildBest} />
      </div>
    </FigureFrame>
  )
}
