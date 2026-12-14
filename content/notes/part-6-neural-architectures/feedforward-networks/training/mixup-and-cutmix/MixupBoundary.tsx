import { useCallback, useMemo, useState } from 'react'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { GRID_X, GRID_Y, type MixupFit, type MixupInput, type MixupStudy } from '../_shared/mixup-run'

const X_RANGE: [number, number] = [GRID_X[0] ?? -1.6, GRID_X[GRID_X.length - 1] ?? 2.6]
const Y_RANGE: [number, number] = [GRID_Y[0] ?? -1.1, GRID_Y[GRID_Y.length - 1] ?? 1.7]

/** Empirical risk minimisation against mixup on two moons, each beside the Bayes boundary. */
export function MixupBoundary() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 0.4, epochs: 400, learningRate: 0.01, nTrain: 60, noise: 0.25, seed: 1 })
  const input = useMemo((): MixupInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, MixupStudy>({
        name: 'training',
        module: 'training/_shared/mixup-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<MixupStudy>({ stages, inputs: [input] })
  // Keep showing the last finished study while the next one trains.
  const [last, setLast] = useState<MixupStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )

  const makeBuild = useCallback(
    (fit: MixupFit | undefined, showPairs: boolean) => (fig: Figure) => {
      if (!result || !fit)
        return cartesian([], { figure: fig, aspect: 'equal', x: { limits: X_RANGE }, y: { limits: Y_RANGE } })
      const cls = (c: number) => ({
        x: result.x.filter((_, i) => result.label[i] === c),
        y: result.y.filter((_, i) => result.label[i] === c),
      })
      const pairs = showPairs ? result.pairs : []
      return cartesian(
        [
          heatmap(fit.grid, { x: GRID_X, y: GRID_Y, ramp, range: [0, 1], centre: 0.5, label: '$P(\\text{class } 1)$' }),
          contours(result.bayes, {
            x: GRID_X,
            y: GRID_Y,
            levels: [0.5],
            colour: t.fg,
            dash: 'dashed',
            labels: false,
            name: 'Bayes boundary',
          }),
          contours(fit.grid, {
            x: GRID_X,
            y: GRID_Y,
            levels: [0.5],
            colour: t.fg,
            labels: false,
            name: 'network boundary',
          }),
          ...(pairs.length > 0
            ? [
                lines(
                  pairs.map((p, i) => ({
                    ...(i === 0 ? { name: 'mixed pair' } : {}),
                    x: [p.a[0], p.b[0]],
                    y: [p.a[1], p.b[1]],
                    colour: t.muted,
                    width: 1,
                  })),
                ),
                points([
                  {
                    name: 'mixed input',
                    x: pairs.map((p) => p.mixed[0]),
                    y: pairs.map((p) => p.mixed[1]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 7,
                  },
                ]),
              ]
            : []),
          points([
            { name: 'class 0', ...cls(0), colour: t.tab0, size: 6 },
            { name: 'class 1', ...cls(1), colour: t.tab1, size: 6 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      )
    },
    [result, ramp, t],
  )
  const buildErm = useMemo(() => makeBuild(result?.erm, false), [makeBuild, result])
  const buildMixup = useMemo(() => makeBuild(result?.mixup, true), [makeBuild, result])

  const pair = (f: (m: MixupFit) => number) =>
    result ? `${formatNumber(f(result.erm))} / ${formatNumber(f(result.mixup))}` : '…'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mixup on two moons"
      caption="The same network (two hidden layers of 64 units) trained on the same points by full-batch Adam, left on the plain examples, right with mixup. Colour is the network's probability of class 1; the solid line is its decision boundary and the dashed line the Bayes boundary from the true distribution. Grey segments join some training pairs of one mixup batch, with the mixed inputs as ink diamonds: each is trained to output $\lambda$ on one label and $1 - \lambda$ on the other. Readouts compare the plain network with the mixup network on 2000 test points; the posterior gap is the mean distance between the network's probability of class 1 and the true one."
      controls={
        <>
          <NumberField
            label="$\alpha$"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.05}
            max={10}
            log
            ladder={[0.1, 0.2, 0.4, 1, 2]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 200, 400, 800]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField
            label="training points"
            value={values.nTrain}
            onChange={(v) => set({ nTrain: v })}
            min={10}
            max={400}
            integer
            ladder={[30, 60, 120, 240]}
          />
          <NumberField
            label="noise"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.02}
            max={0.5}
            step={0.01}
            ladder={[0.1, 0.15, 0.25, 0.35]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'test accuracy (plain / mixup)', value: pair((m) => m.accuracy) },
        { label: 'test NLL, nats', value: pair((m) => m.nll) },
        { label: 'mean confidence', value: pair((m) => m.confidence) },
        { label: 'posterior gap', value: pair((m) => m.posteriorGap) },
        { label: 'Bayes accuracy', value: result ? formatNumber(result.bayesAccuracy) : '…' },
        { label: 'status', value: status },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={4.2 / 2.8} build={buildErm} />
        <ResponsiveChart className="min-w-0" aspect={4.2 / 2.8} build={buildMixup} />
      </div>
    </FigureFrame>
  )
}
