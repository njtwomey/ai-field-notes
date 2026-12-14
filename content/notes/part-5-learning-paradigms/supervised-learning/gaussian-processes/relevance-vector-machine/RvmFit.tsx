import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { fitSincRvm, sinc, sincSample } from '../_shared/relevance-vector'

const GRID = toFlat(linspace(-15, 15, 241))
const X_RANGE: [number, number] = [-15, 15]
const Y_RANGE: [number, number] = [-0.6, 1.4]

/** RVM regression of noisy sinc data: the fit uses only the few training inputs whose bumps survive. */
export function RvmFit() {
  const t = useTokens()
  const { values: state, set } = useParams({ n: 50, noise: 0.1, width: 2, seed: 1 })

  const data = useMemo(() => sincSample(state.n, state.noise, state.seed), [state.n, state.noise, state.seed])
  const r = useMemo(() => fitSincRvm(data.x, data.y, state.width, GRID), [data, state.width])

  // The pruning trace from the first update on, for a log axis.
  const trace = useMemo(() => {
    const from = r.trace.steps.findIndex((s) => s >= 1)
    return from < 0
      ? { steps: [] as number[], relevant: [] as number[] }
      : { steps: r.trace.steps.slice(from), relevant: r.trace.relevant.slice(from) }
  }, [r])
  const updates = trace.steps.length === 0 ? 0 : trace.steps[trace.steps.length - 1]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'sin x / x', x: GRID, y: GRID.map(sinc), colour: t.muted, dash: 'dashed' },
            {
              name: 'predictive + 2 sd',
              x: GRID,
              y: r.mean.map((m, i) => m + 2 * r.sd[i]),
              colour: t.tab0,
              dash: 'dashed',
            },
            {
              name: 'predictive − 2 sd',
              x: GRID,
              y: r.mean.map((m, i) => m - 2 * r.sd[i]),
              colour: t.tab0,
              dash: 'dashed',
            },
            { name: 'predictive mean', x: GRID, y: r.mean, colour: t.tab0 },
          ]),
          points([
            { name: 'data', x: data.x, y: data.y, colour: t.tab1 },
            {
              name: 'relevance vectors',
              x: r.relevant.map((i) => data.x[i]),
              y: r.relevant.map((i) => data.y[i]),
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'y', limits: Y_RANGE } },
      ),
    [r, data, t],
  )

  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'bumps left', x: trace.steps, y: trace.relevant, colour: t.tab0, step: 'end' }])], {
        figure: fig,
        x: { label: 'evidence update', scale: 'log', limits: [1, Math.max(10, updates)] },
        y: { label: 'bumps left', limits: [0, data.x.length] },
      }),
    [trace, updates, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A sparse kernel regression"
      caption="Top: noisy samples of $\sin x / x$ fitted by a relevance vector machine with one Gaussian bump of the chosen width per training input, plus an intercept. Every bump's weight has its own prior precision, re-estimated from the marginal likelihood until most precisions diverge and their bumps are pruned. The diamonds are the training inputs whose bumps remain, the relevance vectors. They are a small fraction of the data. The noise level is estimated too. Beyond the data, at both ends, the band narrows toward the noise level: the model has no basis functions there, so its only uncertainties are the noise and the intercept. Bottom: the number of bumps left after each evidence update, on a log scale of updates. Most go within the first few dozen updates; the last few take hundreds."
      controls={
        <>
          <NumberField
            label="training points N"
            value={state.n}
            onChange={(n) => set({ n })}
            min={10}
            max={100}
            step={5}
            integer
          />
          <NumberField
            label="noise sd"
            value={state.noise}
            onChange={(noise) => set({ noise })}
            min={0.02}
            max={0.4}
            step={0.01}
          />
          <NumberField
            label="bump width"
            value={state.width}
            onChange={(width) => set({ width })}
            min={0.5}
            max={4}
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
      readouts={[
        { label: 'relevance vectors', value: `${r.relevant.length} of ${data.x.length}` },
        { label: 'estimated noise sd 1/√β', value: formatNumber(r.noiseSd) },
        { label: 'evidence updates', value: String(updates) },
      ]}
    >
      <ResponsiveChart aspect={720 / 380} narrowAspect={1.3} build={build} />
      <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildTrace} />
    </FigureFrame>
  )
}
