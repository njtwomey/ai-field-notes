import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import type { LandscapeInput, LandscapeStudy, Pairing, View } from '../_shared/landscape-run'

/** Two trained networks, the straight path and a trained curve between them, and the loss surface around them. */
export function ModeConnectivity() {
  const t = useTokens()
  const { values, set } = useParams({
    pairing: 'independent' as Pairing,
    spawnEpoch: 5,
    epochs: 60,
    curveSteps: 300,
    view: 'plane' as View,
    seed: 1,
  })
  const input = useMemo((): LandscapeInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, LandscapeStudy>({
        name: 'training',
        module: 'training/_shared/landscape-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<LandscapeStudy>({ stages, inputs: [input] })
  // Keep showing the last finished study while the next one trains.
  const [last, setLast] = useState<LandscapeStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  const buildSurface = useCallback(
    (fig: Figure) => {
      if (!run) return cartesian([], { figure: fig, x: { limits: [-0.35, 1.35] }, y: { limits: [-0.5, 1.3] } })
      const plane = run.b !== undefined
      const z = run.losses.map((row) => row.map((v) => Math.log10(Math.max(v, 1e-4))))
      const marks = plane
        ? [
            { x: run.a[0], y: run.a[1], label: '$\\theta_A$' },
            { x: run.b?.[0] ?? 1, y: run.b?.[1] ?? 0, label: '$\\theta_B$' },
            { x: run.c?.[0] ?? 0, y: run.c?.[1] ?? 1, label: '$\\theta_C$' },
          ]
        : [{ x: 0, y: 0, label: '$\\theta_A$' }]
      return cartesian(
        [
          heatmap(z, { x: run.alphas, y: run.betas, ramp: palette.sequential, label: '$\\log_{10}$ training loss' }),
          ...(plane
            ? [
                lines([
                  { name: 'straight path', x: [0, 1], y: [0, 0], colour: t.tab0, dash: 'dashed', width: 2 },
                  { name: 'trained curve', x: run.curveX, y: run.curveY, colour: t.tab1, width: 2 },
                ]),
              ]
            : []),
          points([
            {
              x: marks.map((m) => m.x),
              y: marks.map((m) => m.y),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
              labels: marks.map((m) => m.label),
              labelOffset: [8, -8],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          x: {
            label: plane ? '$\\alpha$ ($\\theta_A$ at 0, $\\theta_B$ at 1)' : '$\\alpha$ along random direction 1',
            limits: [run.alphas[0] ?? 0, run.alphas[run.alphas.length - 1] ?? 1],
          },
          y: {
            label: plane ? '$\\beta$ (towards $\\theta_C$)' : '$\\beta$ along random direction 2',
            limits: [run.betas[0] ?? 0, run.betas[run.betas.length - 1] ?? 1],
          },
        },
      )
    },
    [run, t],
  )

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                { name: 'straight path', x: run.ts, y: run.linear, colour: t.tab0, dash: 'dashed' },
                { name: 'trained curve', x: run.ts, y: run.curve, colour: t.tab1 },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'position $t$ along the path', limits: [0, 1] },
          y: { label: 'training loss', limits: [0, run ? 1.05 * Math.max(...run.linear, ...run.curve, 1e-3) : 1] },
        },
      ),
    [run, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mode connectivity on two moons"
      caption="Two copies of a small network (two hidden layers of 16 units) trained on the same 200 points with minibatch Adam, from two random initialisations or from one run split into two after a number of epochs. Left, plane view: the logarithm of the training loss over the plane through the two solutions $\theta_A$ and $\theta_B$ and the control point $\theta_C$ of a quadratic Bézier curve, which is trained to keep the loss low along the whole curve; the dashed line is the straight path and the solid curve the trained one. Random view: the loss around $\theta_A$ along two random directions scaled filter by filter. Right: the loss along each path; the barrier is the largest rise above the straight line joining the two end losses."
      controls={
        <>
          <Choice
            label="pair of networks"
            value={values.pairing}
            options={[
              { value: 'independent', label: 'independent' },
              { value: 'spawn', label: 'split from one run' },
            ]}
            onChange={(v) => set({ pairing: v as Pairing })}
          />
          <NumberField
            label="split after epoch"
            value={values.spawnEpoch}
            onChange={(v) => set({ spawnEpoch: v })}
            min={0}
            max={60}
            integer
            ladder={[0, 1, 5, 20]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={5}
            max={300}
            integer
            ladder={[30, 60, 120]}
          />
          <NumberField
            label="curve training steps"
            value={values.curveSteps}
            onChange={(v) => set({ curveSteps: v })}
            min={0}
            max={2000}
            integer
            ladder={[0, 100, 300, 1000]}
          />
          <Choice
            label="surface"
            value={values.view}
            options={[
              { value: 'plane', label: 'plane through $\\theta_A, \\theta_B, \\theta_C$' },
              { value: 'random', label: 'random directions around $\\theta_A$' },
            ]}
            onChange={(v) => set({ view: v as View })}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'barrier, straight path', value: run ? formatNumber(run.linearBarrier) : '…' },
        { label: 'barrier, trained curve', value: run ? formatNumber(run.curveBarrier) : '…' },
        {
          label: 'loss at $\\theta_A$ / $\\theta_B$',
          value: run ? `${formatNumber(run.lossA)} / ${formatNumber(run.lossB)}` : '…',
        },
        { label: 'distance $\\|\\theta_B - \\theta_A\\|$', value: run ? formatNumber(run.distance) : '…' },
        { label: 'status', value: status },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildSurface} />
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildPaths} />
      </div>
    </FigureFrame>
  )
}
