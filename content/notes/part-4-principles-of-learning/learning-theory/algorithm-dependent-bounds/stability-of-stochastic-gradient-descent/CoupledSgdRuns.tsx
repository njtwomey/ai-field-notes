import { useCallback, useMemo, useState } from 'react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, mul, sin, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { CoupledInput, SgdPath } from '../_shared/coupled-sgd.stage'

const NOISE = 0.3
const PANEL = 320
const HANDLE = chain(onGrid(0.01), inBox([-1, 1], [-2, 2]))
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/** m pairs with x uniform on [−1, 1] and y = sin(πx) + ε, ε ~ N(0, noise²), as plain arrays. */
function drawTrainingSet(seed: number, m: number, noise: number) {
  const g = new Generator(keyFromPath(0, 'sgd-stability/data', seed))
  const x = g.uniform([m], -1, 1)
  const y = add(sin(mul(x, Math.PI)), g.normal([m], 0, noise))
  return { x: Float64Array.from(x.data), y: Float64Array.from(toFlat(y)) }
}

const NONE: { a: SgdPath; b: SgdPath } = { a: { slope: [], intercept: [] }, b: { slope: [], intercept: [] } }

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * The coupling in the proof of stability for SGD: two runs on samples that differ in one example, visiting the
 * examples in the same order. Their parameters separate only when the differing example is visited.
 */
export function CoupledSgdRuns() {
  const tk = useTokens()
  const { values, set } = useParams({ m: 20, epochs: 50, eta: 0.02, alpha: 0, zx: 0.8, zy: -1.8, seed: 2 })
  const { m, epochs, eta, alpha, zx, zy, seed } = values
  const data = useMemo(() => drawTrainingSet(seed, m, NOISE), [m, seed])
  // Both runs train in the stage worker; the last pair stays drawn (faded) while a new pair trains.
  const stages = useMemo(
    () => [
      contentStage<undefined, { a: SgdPath; b: SgdPath }>({
        name: 'training',
        module: 'algorithm-dependent-bounds/_shared/coupled-sgd',
        fn: 'coupledSgd',
        input: (): CoupledInput => ({ x: Array.from(data.x), y: Array.from(data.y), zx, zy, eta, alpha, epochs, seed }),
      }),
    ],
    [data, zx, zy, eta, alpha, epochs, seed],
  )
  const job = useJob<{ a: SgdPath; b: SgdPath }>({ stages, inputs: [data, zx, zy, eta, alpha, epochs, seed] })
  const runs = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const opacity = job.phase === 'running' ? 0.4 : 1
  const last = runs.a.slope.length - 1
  const distance =
    last < 0
      ? NaN
      : Math.hypot(runs.a.slope[last] - runs.b.slope[last], runs.a.intercept[last] - runs.b.intercept[last])

  const buildData = useCallback(
    (fig: Figure) => {
      const line = (r: { slope: number[]; intercept: number[] }) => [
        r.intercept[last] - r.slope[last],
        r.intercept[last] + r.slope[last],
      ]
      return cartesian(
        [
          ...(last < 0
            ? []
            : [
                lines([
                  {
                    name: 'final fit on $S$',
                    x: [-1, 1],
                    y: line(runs.a),
                    colour: tk.muted,
                    width: 1,
                    opacity: 0.7 * opacity,
                    dash: 'dashed',
                  },
                  { name: 'final fit on $S^{(1)}$', x: [-1, 1], y: line(runs.b), colour: tk.tab0, width: 2, opacity },
                ]),
              ]),
          points([
            { name: 'shared training points', x: data.x.subarray(1), y: data.y.subarray(1), colour: tk.tab1, size: 5 },
            { name: 'replaced point $z_1$', x: [data.x[0]], y: [data.y[0]], colour: tk.muted, size: 8 },
            { name: "replacement $z_1'$", x: [zx], y: [zy], colour: tk.fg, size: 9, symbol: 'diamond' },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [-1, 1] }, y: { label: '$y$', limits: [-2, 2] } },
      )
    },
    [runs, last, opacity, data, zx, zy, tk],
  )
  const buildParams = useCallback(
    (fig: Figure) =>
      cartesian(
        last < 0
          ? []
          : [
              lines([
                {
                  name: 'run on $S$',
                  x: runs.a.intercept,
                  y: runs.a.slope,
                  colour: tk.muted,
                  width: 1,
                  opacity: 0.7,
                  dash: 'dashed',
                  markers: true,
                },
                {
                  name: 'run on $S^{(1)}$',
                  x: runs.b.intercept,
                  y: runs.b.slope,
                  colour: tk.tab0,
                  width: 2,
                  markers: true,
                  opacity,
                },
              ]),
              points([
                {
                  name: 'final parameters',
                  x: [runs.a.intercept[last], runs.b.intercept[last]],
                  y: [runs.a.slope[last], runs.b.slope[last]],
                  colour: tk.fg,
                  size: 8,
                  symbol: 'diamond',
                },
              ]),
            ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'intercept $b$', ...(last < 0 ? { limits: [-1, 1] as [number, number] } : {}) },
          y: { label: 'slope $w$', ...(last < 0 ? { limits: [-1, 1] as [number, number] } : {}) },
        },
      ),
    [runs, last, opacity, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two SGD runs that differ in one example"
      controls={
        <>
          <NumberField
            label="training points $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={5}
            max={200}
            integer
            ladder={[10, 20, 50, 200]}
          />
          <NumberField
            label="epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={200}
            integer
            ladder={[1, 5, 20, 50, 200]}
          />
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.001}
            max={1}
            log
            ladder={[0.01, 0.02, 0.1, 0.3]}
          />
          <NumberField
            label="penalty $\lambda$ on $(\lambda/2)w^2$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={10}
            ladder={[0, 0.1, 1]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'distance between final parameters', value: fmt(distance) },
        { label: 'examples visited per run', value: formatNumber(epochs * m) },
      ]}
      caption={`Stochastic gradient descent fits a line $y = wx + b$ by least squares (loss $\\tfrac{1}{2}(y - wx - b)^2$ plus $(\\lambda/2)w^2$) with a constant step size $\\eta$, starting from $w = b = 0$. Left: the training points, drawn from $y = \\sin(\\pi x) + \\varepsilon$ with noise standard deviation ${NOISE}, and the final fits on $S$ (grey, dashed) and $S^{(1)}$ (blue). The orange points are shared by both samples. The grey point is the first example $z_1$; drag the green point to choose its replacement $z_1'$. Right: the parameters $(b, w)$ after each epoch for the run on $S$ (grey, dashed) and the run on $S^{(1)}$ (blue, solid), with the final parameters as ink diamonds. Both runs visit the examples in the same random order, as in the coupling argument of the stability proof, so they take identical steps except when the replaced example is visited. With the opening small step size the gap between the runs grows steadily with the number of epochs, as the bound $2L^2\\eta T/m$ predicts, until it nears the distance between the two least-squares solutions. A larger $\\eta$ separates the runs within the first epoch, after which they jitter around those solutions. A penalty $\\lambda > 0$ pulls both runs towards $w = 0$ and shrinks the gap. More training points make each visit to the replaced example a smaller share of the steps, so the runs stay closer.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / PANEL}
          narrowAspect={350 / PANEL}
          build={buildData}
          overlay={
            <DraggablePoints
              points={[[zx, zy]]}
              constrain={HANDLE}
              colour={tk.tab2}
              labels={['z₁′']}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ zx: q[0], zy: q[1] })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildParams} />
      </div>
    </FigureFrame>
  )
}
