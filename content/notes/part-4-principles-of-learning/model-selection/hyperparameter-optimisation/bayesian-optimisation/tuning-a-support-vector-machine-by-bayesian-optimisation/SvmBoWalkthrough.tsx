import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, usePlayback, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { sample } from 'omai-engine/space'
import { iterate } from 'omai-engine/trace'
import { bayesianOptimisationAlgorithm } from 'omai-engine/tune'
import palette from '@design/palette.json'
import { SVM_BEST, SVM_HI, SVM_LO, SVM_SPACE, svmError, svmNoisyError, svmRaster } from '../../_shared/svmSurface'

/** Evaluations in the initial design: scrambled Sobol' points drawn from the run's seed. */
const INIT = 5
/** The colour range of the error maps, clipped so that the valley of good settings shows. */
const ERROR_RANGE: [number, number] = [SVM_BEST, 0.15]
const WIDTH = [SVM_HI[0] - SVM_LO[0], SVM_HI[1] - SVM_LO[1]]

/** The running best of a list of observed values, with the true error of the setting that holds it. */
function incumbentTrace(observed: readonly number[], truth: readonly number[]) {
  const best: number[] = []
  const bestTruth: number[] = []
  observed.forEach((v, i) => {
    const keep = i > 0 && best[i - 1] <= v
    best.push(keep ? best[i - 1] : v)
    bestTruth.push(keep ? bestTruth[i - 1] : truth[i])
  })
  return { best, bestTruth }
}

/**
 * One run of Gaussian-process expected improvement on the tabulated SVM error, scrubbed one evaluation at a time,
 * against random search with the same budget.
 */
export function SvmBoWalkthrough() {
  const t = useTokens()
  const { values, set } = useParams({ budget: 30, noise: 0, seed: 1 })
  const { budget, noise, seed } = values

  const runs = useMemo(() => {
    const noisy = svmNoisyError(noise)
    const alg = bayesianOptimisationAlgorithm(
      (x, key) => noisy(x[0], x[1], key),
      { lo: [...SVM_LO], hi: [...SVM_HI] },
      { init: INIT },
    )
    const states = Array.from(
      iterate(alg, { maxSteps: budget - INIT, key: keyFromPath(0, `svm-bo/${seed}`) }),
      (s) => s.state,
    )
    const grid = states[0].grid
    const nGamma = grid.findIndex((p, i) => i > 0 && p[0] !== grid[0][0])
    const cAxis = Array.from({ length: grid.length / nGamma }, (_, i) => grid[i * nGamma][0])
    const gammaAxis = Array.from({ length: nGamma }, (_, j) => grid[j][1])
    const last = states[states.length - 1]
    const boPoints = last.x.map((p) => [p[0], p[1]] as const)
    const bo = incumbentTrace(
      last.y,
      boPoints.map(([c, g]) => svmError(c, g)),
    )
    // Random search: N independent uniform draws on the same box, each scored with the same evaluation noise.
    const rsPoints = Array.from({ length: budget }, (_, k) => {
      const p = sample(SVM_SPACE, keyFromPath(0, `svm-random/${seed}`, 'trial', k)) as Record<string, number>
      return [p.logC, p.logGamma] as const
    })
    const rsTruth = rsPoints.map(([c, g]) => svmError(c, g))
    const rsObserved = rsPoints.map(([c, g], k) => noisy(c, g, keyFromPath(0, `svm-random/${seed}`, 'noise', k)))
    return { states, cAxis, gammaAxis, nGamma, boPoints, bo, rsPoints, rs: incumbentTrace(rsObserved, rsTruth) }
  }, [budget, noise, seed])

  const truthMap = useMemo(() => {
    const m = svmRaster(81)
    return heatmap(m.z, {
      x: m.cAxis,
      y: m.gammaAxis,
      ramp: palette.sequential,
      range: ERROR_RANGE,
      label: 'cross-validated error',
    })
  }, [])
  const runKey = `${budget}|${noise}|${seed}`
  const pb = usePlayback(runs.states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [runKey, pause, seek])
  const at = Math.min(pb.frame, runs.states.length - 1)
  const s = runs.states[at]
  const n = s.evaluations

  const maps = useMemo(() => {
    // The grid's last coordinate (log γ) varies fastest; a heatmap's rows run along y.
    const field = (v: readonly number[]) =>
      runs.gammaAxis.map((_, j) => runs.cAxis.map((_, i) => v[i * runs.nGamma + j]))
    return {
      mean: heatmap(field(s.mean), {
        x: runs.cAxis,
        y: runs.gammaAxis,
        ramp: palette.sequential,
        range: ERROR_RANGE,
        label: 'posterior mean',
      }),
      acq: heatmap(field(s.acquisition), {
        x: runs.cAxis,
        y: runs.gammaAxis,
        ramp: palette.sequential,
        label: 'expected improvement',
      }),
      next: s.next,
    }
  }, [s, runs])

  const seen = runs.boPoints.slice(0, n)
  const random = runs.rsPoints.slice(0, n)
  const evals = Array.from({ length: budget }, (_, i) => i + 1)
  const box = {
    x: { label: '$\\log_{10} C$', limits: [SVM_LO[0], SVM_HI[0]] as const },
    y: { label: '$\\log_{10} \\gamma$', limits: [SVM_LO[1], SVM_HI[1]] as const },
  }

  const buildTruth = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          truthMap,
          points([
            {
              name: 'random search',
              x: random.map((p) => p[0]),
              y: random.map((p) => p[1]),
              colour: t.tab2,
              size: 6,
              opacity: 0.7,
            },
            { name: 'Bayesian optimisation', x: seen.map((p) => p[0]), y: seen.map((p) => p[1]), colour: t.tab1 },
            { name: 'latest evaluation', x: [seen[n - 1][0]], y: [seen[n - 1][1]], colour: t.tab1, size: 12 },
            { name: 'next evaluation', x: [maps.next[0]], y: [maps.next[1]], colour: t.fg, size: 10 },
          ]),
        ],
        { figure: fig, title: 'error and evaluations', ...box },
      ),
    [truthMap, random, seen, n, maps, t],
  )
  const buildMean = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          maps.mean,
          points([
            { name: 'Bayesian optimisation', x: seen.map((p) => p[0]), y: seen.map((p) => p[1]), colour: t.tab1 },
          ]),
        ],
        { figure: fig, title: 'posterior mean $\\mu_t$', ...box },
      ),
    [maps, seen, t],
  )
  const buildAcq = useCallback(
    (fig: Figure) =>
      cartesian(
        [maps.acq, points([{ name: 'next evaluation', x: [maps.next[0]], y: [maps.next[1]], colour: t.fg, size: 10 }])],
        { figure: fig, title: 'expected improvement $\\alpha_t$', ...box },
      ),
    [maps, t],
  )
  const buildProgress = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'lowest error',
              x: [1, budget],
              y: [SVM_BEST, SVM_BEST],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'random search', x: evals, y: runs.rs.bestTruth, colour: t.tab2, width: 2 },
            {
              name: 'Bayesian optimisation',
              x: evals.slice(0, n),
              y: runs.bo.bestTruth.slice(0, n),
              colour: t.tab1,
              width: 2,
            },
            ...(noise > 0
              ? [
                  {
                    name: 'Bayesian optimisation, observed score',
                    x: evals.slice(0, n),
                    y: runs.bo.best.slice(0, n),
                    colour: t.tab1,
                    width: 2,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'progress',
          x: { label: 'evaluations', limits: [1, budget], format: (v) => (Number.isInteger(v) ? String(v) : '') },
          y: { label: 'error of the incumbent', limits: [noise > 0 ? 0 : 0.035, 0.13] },
        },
      ),
    [budget, evals, runs, n, noise, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Expected improvement against random search on an SVM's error surface"
      caption="Top left: the cross-validated error of an RBF support vector machine over $\log C$ and $\log \gamma$ (colour, clipped at 0.15), the evaluations of Bayesian optimisation so far (orange; the latest one larger), the next one it chose (ink) and as many random-search trials (green). Top right: the Gaussian-process posterior mean after those evaluations, on the same colour scale. Bottom left: expected improvement over the 41 by 41 candidate grid; its maximum is the next evaluation. Bottom right: the true error of the configuration each method would return (Bayesian optimisation orange, random search green), against the number of evaluations, above the lowest error (grey dashed). Step through with the player. Add evaluation noise to see the search chase lucky scores: the observed incumbent (orange dashed) falls far below its true error."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="evaluations $N$"
              value={budget}
              onChange={(v) => set({ budget: v })}
              min={INIT + 1}
              max={50}
              integer
              ladder={[15, 20, 30, 40]}
            />
            <NumberField
              label="evaluation noise sd"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.05}
              ladder={[0, 0.01, 0.02]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={99}
              integer
              ladder={[1, 2, 3, 4]}
            />
          </div>
          <Player controller={pb} stamp={(f) => `${INIT + f} evaluations`} />
        </div>
      }
      readouts={[
        { label: 'evaluations $t$', value: String(n) },
        { label: 'incumbent $f^*_t$ (observed)', value: formatNumber(s.best) },
        { label: 'its true error', value: formatNumber(runs.bo.bestTruth[n - 1]) },
        { label: 'at $(\\log C, \\log \\gamma)$', value: `(${formatNumber(s.bestX[0])}, ${formatNumber(s.bestX[1])})` },
        { label: 'random search, true error', value: formatNumber(runs.rs.bestTruth[n - 1]) },
        { label: 'lowest error in the table', value: formatNumber(SVM_BEST) },
        {
          label: 'length-scales (unit box)',
          value: s.hyper.lengthScales.map((l, j) => formatNumber(l / WIDTH[j])).join(', '),
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.1} build={buildTruth} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.1} build={buildMean} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.1} build={buildAcq} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.1} build={buildProgress} />
      </div>
    </FigureFrame>
  )
}
