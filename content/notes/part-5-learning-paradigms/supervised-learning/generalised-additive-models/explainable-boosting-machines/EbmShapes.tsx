import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const mean = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

const N = 500
const N_TEST = 1000
const BINS = 32
const ROUNDS = 3000
const NOISE = 0.4
const TRUE: [(x: number) => number, (x: number) => number] = [
  (x) => Math.sin(2 * Math.PI * x),
  (x) => 4 * (x - 0.5) ** 2 - 1 / 3,
]
const GRID = toFlat(linspace(0, 1, 101))
/** Player frames over rounds 1..ROUNDS on a log scale, so the early rounds, where the shapes change most, play slowly. */
const FRAMES = 240
const roundAt = (f: number) => Math.min(ROUNDS, Math.max(1, Math.round(ROUNDS ** (f / (FRAMES - 1)))))
const bin = (x: number) => Math.min(BINS - 1, Math.floor(x * BINS))

type Sample = { bins: [number[], number[]]; y: number[] }

function sample(r: Generator, n: number): Sample {
  const x = Array.from({ length: n }, () => [item(r.uniform([])), item(r.uniform([]))])
  return {
    bins: [x.map(([a]) => bin(a)), x.map(([, b]) => bin(b))],
    y: x.map(([a, b]) => TRUE[0](a) + TRUE[1](b) + NOISE * item(r.normal([]))),
  }
}

/**
 * Cyclic boosting: in every round, for each feature in turn, fit a two-leaf tree on that feature's bins to the current
 * residuals and add it with learning rate ν. Records both shape functions after every round.
 */
function boost(train: Sample, test: Sample, nu: number) {
  const intercept = mean(train.y)
  const shape = [Array(BINS).fill(0), Array(BINS).fill(0)]
  const pred = train.y.map(() => intercept)
  const history: { shapes: number[][]; trainRmse: number; testRmse: number }[] = []
  for (let m = 0; m < ROUNDS; m++) {
    for (const j of [0, 1]) {
      const sum = Array(BINS).fill(0)
      const count = Array(BINS).fill(0)
      train.bins[j].forEach((b, i) => {
        sum[b] += train.y[i] - pred[i]
        count[b]++
      })
      const total = sum.reduce((a, b) => a + b, 0)
      // The best split maximises S_L²/n_L + S_R²/n_R, the drop in squared error for a two-leaf fit.
      let [best, cut, sL, nL] = [-Infinity, 0, 0, 0]
      let [runS, runN] = [0, 0]
      for (let b = 0; b < BINS - 1; b++) {
        runS += sum[b]
        runN += count[b]
        if (runN === 0 || runN === N) continue
        const gain = runS ** 2 / runN + (total - runS) ** 2 / (N - runN)
        if (gain > best) [best, cut, sL, nL] = [gain, b, runS, runN]
      }
      const left = (nu * sL) / nL
      const right = (nu * (total - sL)) / (N - nL)
      for (let b = 0; b < BINS; b++) shape[j][b] += b <= cut ? left : right
      train.bins[j].forEach((b, i) => (pred[i] += b <= cut ? left : right))
    }
    const rmse = (s: Sample, p: number[]) => Math.sqrt(mean(s.y.map((y, i) => (y - p[i]) ** 2)))
    const testPred = test.y.map((_, i) => intercept + shape[0][test.bins[0][i]] + shape[1][test.bins[1][i]])
    history.push({ shapes: shape.map((s) => [...s]), trainRmse: rmse(train, pred), testRmse: rmse(test, testPred) })
  }
  return { history, trainBins: train.bins }
}

export function EbmShapes() {
  const { values, set } = useParams({ nu: 0.01, seed: 2 })
  const { nu, seed } = values
  const tk = useTokens()

  const samples = useMemo(() => {
    const r = new Generator(keyFromPath(0, seed))
    return { train: sample(r, N), test: sample(r, N_TEST) }
  }, [seed])
  const run = useMemo(() => boost(samples.train, samples.test, nu), [samples, nu])
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new boosting run opens at round 1.
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const rounds = roundAt(playback.frame)
  const current = run.history[rounds - 1]
  const bestTest = run.history.reduce((b, h, i) => (h.testRmse < run.history[b].testRmse ? i : b), 0)

  const panel = useCallback(
    (j: 0 | 1) => (fig: Figure) => {
      // Centre each shape over the training points, as EBM reports it; the intercept carries the mean.
      const c = mean(run.trainBins[j].map((b) => current.shapes[j][b]))
      const trueMean = mean(GRID.map(TRUE[j]))
      const xs = Array.from({ length: BINS }, (_, b) => [b / BINS, (b + 1) / BINS]).flat()
      const ys = current.shapes[j].flatMap((v) => [v - c, v - c])
      const sub = j === 0 ? '₁' : '₂'
      return cartesian(
        [
          lines([
            {
              name: 'true effect',
              x: GRID,
              y: GRID.map((g) => TRUE[j](g) - trueMean),
              colour: tk.tab2,
              dash: 'dashed',
            },
            { name: `f${sub} (step function)`, x: xs, y: ys, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: `x${sub}`, limits: [0, 1] },
          y: { label: `f${sub}(x${sub})`, limits: [-1.4, 1.4] },
        },
      )
    },
    [run, current, tk],
  )
  const build0 = useMemo(() => panel(0), [panel])
  const build1 = useMemo(() => panel(1), [panel])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Cyclic boosting builds an additive model of step functions"
      caption="Five hundred points from $y = \sin(2\pi x_1) + 4(x_2 - \tfrac{1}{2})^2$ plus noise with standard deviation 0.4. Each feature is cut into 32 bins. Every round fits a two-leaf tree to the residuals on $x_1$ alone, adds it with learning rate $\nu$, then does the same for $x_2$. Each shape function is the running sum of these steps. With $\nu = 0.01$ the shapes grow slowly and the round order hardly matters; with $\nu = 1$ each tree takes its full step and the shapes become ragged sooner. The test error is measured on a thousand fresh points; its floor is the noise, 0.4. Play to watch the shapes grow over rounds 1 to 3000, on a log scale of rounds."
      controls={
        <>
          <NumberField
            label="learning rate ν"
            value={nu}
            onChange={(v) => set({ nu: v })}
            min={0.0001}
            max={1}
            log
            ladder={[0.01, 0.1, 1]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `round ${roundAt(f)} of ${ROUNDS}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'rounds', value: String(rounds) },
        { label: 'train RMSE', value: formatNumber(current.trainRmse) },
        { label: 'test RMSE', value: formatNumber(current.testRmse) },
        {
          label: 'best test RMSE (round)',
          value: `${formatNumber(run.history[bestTest].testRmse)} (${bestTest + 1})`,
        },
      ]}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 240} build={build0} />
        <ResponsiveChart className="min-w-0" aspect={360 / 240} build={build1} />
      </div>
    </FigureFrame>
  )
}
