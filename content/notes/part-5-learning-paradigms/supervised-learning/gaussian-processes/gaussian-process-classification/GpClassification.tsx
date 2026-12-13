import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { laplaceClassifier } from '../_shared/laplace'
import { Generator, keyFromPath } from 'omai-engine/random'
import { expit } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(-6, 6, 121))
const X_RANGE: [number, number] = [-6, 6]
const P_RANGE: [number, number] = [-0.05, 1.05]
const F_RANGE: [number, number] = [-7, 7]
const ELL_RANGE: [number, number] = [-0.7, 0.8]
const trueProb = (x: number) => item(expit(3 * Math.sin(0.8 * x)))

/** GP classification in one dimension: latent posterior and predictive probability under the Laplace approximation. */
export function GpClassification() {
  const t = useTokens()
  const { values: state, set } = useParams({ n: 30, logEll: 0.1, sf: 2, seed: 3 })
  const ell = 10 ** state.logEll

  const data = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    const x = Array.from({ length: state.n }, () => -5 + 10 * item(g.uniform([])))
    return { x, t: x.map((v) => (item(g.uniform([])) < trueProb(v) ? 1 : 0)) }
  }, [state.n, state.seed])

  const r = useMemo(() => laplaceClassifier(data.x, data.t, ell, state.sf, GRID), [data, ell, state.sf])

  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'mean + 2 sd',
              x: GRID,
              y: r.mean.map((m, i) => m + 2 * r.sd[i]),
              colour: t.tab0,
              dash: 'dashed',
            },
            {
              name: 'mean − 2 sd',
              x: GRID,
              y: r.mean.map((m, i) => m - 2 * r.sd[i]),
              colour: t.tab0,
              dash: 'dashed',
            },
            { name: 'latent mean', x: GRID, y: r.mean, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: 'latent $f(x)$', limits: F_RANGE } },
      ),
    [r, t],
  )
  const buildProbability = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true p(y = 1 | x)', x: GRID, y: GRID.map(trueProb), colour: t.muted, dash: 'dashed' },
            { name: 'plug-in $\\sigma$(mean)', x: GRID, y: r.mean.map((v: number) => item(expit(v))), colour: t.tab2 },
            { name: 'averaged probability', x: GRID, y: r.averaged, colour: t.tab0 },
          ]),
          points([{ name: 'labels', x: data.x, y: data.t, colour: t.tab1 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$p(y = 1 \\mid x)$', limits: P_RANGE } },
      ),
    [r, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gaussian process classification with the Laplace approximation"
      caption="Binary labels (0 or 1) drawn with probability given by the dashed curve. Left: the Laplace posterior over the latent function $f$, its mean and $\pm 2$ sd. Right: the predicted probability of class 1. The plug-in curve squashes the latent mean through the sigmoid; the averaged curve integrates the sigmoid over the latent posterior. Averaging pulls predictions toward 0.5 where the latent function is uncertain, far from the data and between classes. A large signal sd $\sigma_f$ lets the latent function grow large and the plug-in probability saturate."
      controls={
        <>
          <NumberField
            label="training points $N$"
            value={state.n}
            onChange={(n) => set({ n })}
            min={12}
            max={80}
            step={1}
            integer
          />
          <NumberField
            label="length-scale $\ell$"
            value={ell}
            onChange={(v) =>
              set({ logEll: Math.min(ELL_RANGE[1], Math.max(ELL_RANGE[0], Math.round(Math.log10(v) * 100) / 100)) })
            }
            min={10 ** ELL_RANGE[0]}
            max={10 ** ELL_RANGE[1]}
            log
          />
          <NumberField
            label="signal sd $\sigma_f$"
            value={state.sf}
            onChange={(sf) => set({ sf })}
            min={0.3}
            max={5}
            step={0.1}
          />
          <NumberField
            label="data seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[{ label: 'Newton iterations', value: String(r.iterations) }]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildLatent} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildProbability} />
      </div>
    </FigureFrame>
  )
}
