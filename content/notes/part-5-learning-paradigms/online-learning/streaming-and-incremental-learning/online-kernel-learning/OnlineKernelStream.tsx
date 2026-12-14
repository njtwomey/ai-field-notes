import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  fourierTrace,
  hindsight,
  krlsTrace,
  LENGTH_SCALE,
  normaTrace,
  sineStream,
  target,
  X_RANGE,
} from '../_shared/online-kernel'

const GRID = Array.from({ length: 121 }, (_, i) => X_RANGE[0] + ((X_RANGE[1] - X_RANGE[0]) * i) / 120)
const RIDGE = 0.1

/**
 * Four online kernel regressors on one noisy sine stream, scrubbed example by example: NORMA with every centre, NORMA
 * truncated to a budget, kernel recursive least squares with a sparse dictionary, and online gradient descent on random
 * Fourier features; their cumulative squared loss beside kernel ridge regression fitted in hindsight.
 */
export function OnlineKernelStream() {
  const { values: fig, set } = useParams({
    budget: 20,
    features: 50,
    eta: 1,
    lambda: 0.01,
    noise: 0.2,
    length: 400,
    seed: 1,
  })
  const { budget, features, eta, lambda, noise, length, seed } = fig
  const t = useTokens()

  const data = useMemo(() => sineStream(seed, length, noise), [seed, length, noise])
  const runs = useMemo(
    () => ({
      full: normaTrace(data, { budget: length, eta, lambda }),
      truncated: normaTrace(data, { budget, eta, lambda }),
      krls: krlsTrace(data, { budget, threshold: 0.01 }),
      fourier: fourierTrace(data, { features, rate: eta, seed }),
      best: hindsight(data, RIDGE),
    }),
    [data, length, budget, features, eta, lambda, seed],
  )

  const walk = usePlayback(length + 1, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [data, budget, features, eta, lambda, pause, seek])
  const step = Math.min(walk.frame, length)

  const learners = useMemo(
    () => [
      { name: 'NORMA, every centre', run: runs.full, colour: t.tab0 },
      { name: `NORMA, last ${budget} centres`, run: runs.truncated, colour: t.tab1 },
      { name: `KRLS, $\\le ${budget}$ centres`, run: runs.krls, colour: t.tab2 },
      { name: `${features} random Fourier features`, run: runs.fourier, colour: t.tab3 },
    ],
    [runs, budget, features, t],
  )

  const buildFit = useCallback(
    (f: Figure) => {
      const seen = data.x.slice(0, step)
      const dictionary = runs.krls.centresAt(step).x
      const atCentres = runs.krls.fitAt(step, dictionary)
      return cartesian(
        [
          lines([
            { name: '$\\sin 2x$', x: GRID, y: GRID.map(target), colour: t.fg, dash: 'dashed', width: 1 },
            ...learners.map((l) => ({ name: l.name, x: GRID, y: l.run.fitAt(step, GRID), colour: l.colour })),
          ]),
          points(
            [
              { name: 'examples seen', x: seen, y: data.y.slice(0, step), colour: t.muted, size: 3, opacity: 0.6 },
              { name: 'KRLS centres', x: dictionary, y: atCentres, colour: t.fg, symbol: 'diamond' as const, size: 7 },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        { figure: f, x: { label: '$x$', limits: [X_RANGE[0], X_RANGE[1]] }, y: { label: '$y$', limits: [-2, 2] } },
      )
    },
    [data, step, runs, learners, t],
  )

  const steps = useMemo(() => Array.from({ length }, (_, i) => i + 1), [length])
  const top = useMemo(
    () => Math.max(...learners.map((l) => l.run.cumulative[length - 1] ?? 0), runs.best.cumulative[length - 1] ?? 0),
    [learners, runs, length],
  )
  const buildLoss = useCallback(
    (f: Figure) =>
      cartesian(
        [
          lines([
            ...learners.map((l) => ({ name: l.name, x: steps, y: l.run.cumulative, colour: l.colour })),
            {
              name: 'kernel ridge in hindsight',
              x: steps,
              y: runs.best.cumulative,
              colour: t.fg,
              dash: 'dashed' as const,
            },
            { name: 'now', x: [step, step], y: [0, top], colour: t.muted, width: 1, dash: 'dotted' as const },
          ]),
        ],
        {
          figure: f,
          x: { label: 'examples $t$', limits: [0, length] },
          y: { label: 'cumulative squared loss', limits: [0, top] },
        },
      ),
    [learners, steps, runs, step, top, t],
  )

  const at = (v: readonly number[]) => (step === 0 ? 0 : (v[step - 1] ?? 0))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Online kernel regression on a sine stream"
      caption={`Inputs arrive uniformly on [−3, 3] with targets $\\sin 2x$ plus Gaussian noise; every learner predicts each example before it learns from it, with the RBF kernel of length scale ${LENGTH_SCALE}. Left: the four fits after the examples so far (grey); the diamonds are the centres kernel recursive least squares (KRLS) keeps, admitted only when an input is far from the span of the ones it has. Right: cumulative squared loss; the dashed ink line is kernel ridge regression fitted to the whole stream in hindsight, so the gap to it is the regret. NORMA's step size is $\\eta/\\sqrt{t}$ and its weight decay $\\lambda$. Truncating NORMA to its newest centres throws away the large early coefficients and costs far more than a well-chosen sparse dictionary. Scrub the stream with the player.`}
      controls={
        <>
          <NumberField
            label="budget B (centres)"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={2}
            max={200}
            step={1}
            integer
            ladder={[5, 10, 20, 50]}
          />
          <NumberField
            label="Fourier features $D$"
            value={features}
            onChange={(v) => set({ features: v })}
            min={2}
            max={400}
            step={1}
            integer
            ladder={[10, 50, 200]}
          />
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.05}
            max={5}
            step={0.05}
            ladder={[0.5, 1, 2]}
          />
          <NumberField
            label="weight decay $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.005}
            ladder={[0.001, 0.01, 0.1]}
          />
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="stream length"
            value={length}
            onChange={(v) => set({ length: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[100, 400, 1000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `example ${k}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'examples seen', value: step },
        { label: 'NORMA centres', value: runs.full.centresAt(step).x.length },
        { label: 'KRLS centres', value: runs.krls.centresAt(step).x.length },
        ...learners.map((l) => ({ label: `loss: ${l.name}`, value: formatNumber(at(l.run.cumulative)) })),
        { label: 'loss: kernel ridge in hindsight', value: formatNumber(at(runs.best.cumulative)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildFit} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
