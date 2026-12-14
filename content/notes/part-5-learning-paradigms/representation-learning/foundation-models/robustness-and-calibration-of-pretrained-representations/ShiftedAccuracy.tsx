import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  INPUT_DIM,
  SHIFT_GRID,
  SPAN_DIM,
  type ShiftRoute,
  type ShiftStudyInput,
  type ShiftStudyResult,
  WISE_ALPHA,
} from '../_shared/two-domain'

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const STEP = SHIFT_GRID[1] ?? 0.25
const MAX_SHIFT = SHIFT_GRID[SHIFT_GRID.length - 1] ?? 3

/**
 * Probe, fine-tune, probe-then-fine-tune and WiSE-FT trained on inputs inside a subspace and tested on inputs pushed off
 * it: accuracy and calibration error against the size of the shift.
 */
export function ShiftedAccuracy() {
  const t = useTokens()
  const { values, set } = useParams({ gamma: 20, labels: 256, learningRate: 0.1, steps: 200, seed: 1, at: 1.5 })
  const { gamma, labels, learningRate, steps, seed, at } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, ShiftStudyResult>({
        name: 'adapting the encoder by each route',
        module: 'foundation-models/_shared/two-domain',
        fn: 'shiftStudy',
        input: (): ShiftStudyInput => ({ gamma, labels, learningRate, steps, seed }),
      }),
    ],
    [gamma, labels, learningRate, steps, seed],
  )
  const job = useJob<ShiftStudyResult>({ stages, inputs: [gamma, labels, learningRate, steps, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const made = run?.input
  const stale =
    made === undefined ||
    made.gamma !== gamma ||
    made.labels !== labels ||
    made.learningRate !== learningRate ||
    made.steps !== steps ||
    made.seed !== seed
  const opacity = stale ? 0.4 : 1
  const pending = job.phase === 'error' ? 'failed' : 'training…'

  const routes: readonly { route: ShiftRoute; name: string; colour: string }[] = useMemo(
    () => [
      { route: 'probe', name: 'linear probe', colour: t.tab0 },
      { route: 'fine-tune', name: 'fine-tune', colour: t.tab1 },
      { route: 'probe-then-fine-tune', name: 'probe, then fine-tune', colour: t.tab2 },
      { route: 'wise-ft', name: `WiSE-FT, $\\alpha$ = ${WISE_ALPHA}`, colour: t.tab4 },
    ],
    [t],
  )

  const eceTop = useMemo(() => {
    const top = Math.max(0, ...(run ? routes.flatMap((r) => run.ece[r.route]) : []))
    return Math.max(0.2, Math.ceil(top * 10) / 10)
  }, [run, routes])

  const curves = useCallback(
    (key: 'accuracy' | 'ece') =>
      lines(
        routes.map((r) => ({
          name: r.name,
          x: run ? run.shifts : [],
          y: run ? run[key][r.route] : [],
          colour: r.colour,
          markers: true,
          opacity,
        })),
      ),
    [run, routes, opacity],
  )

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian([curves('accuracy')], {
        figure: fig,
        title: 'accuracy',
        x: { label: 'shift $s$', limits: [0, MAX_SHIFT] },
        y: { label: 'test accuracy', limits: [0.5, 1] },
      }),
    [curves],
  )

  const buildEce = useCallback(
    (fig: Figure) =>
      cartesian([curves('ece')], {
        figure: fig,
        title: 'calibration',
        x: { label: 'shift $s$', limits: [0, MAX_SHIFT] },
        y: { label: 'expected calibration error', limits: [0, eceTop] },
        legend: false,
      }),
    [curves, eceTop],
  )

  const index = Math.min(SHIFT_GRID.length - 1, Math.max(0, Math.round(at / STEP)))
  const row = (key: 'accuracy' | 'ece') =>
    run ? routes.map((r) => formatNumber(run[key][r.route][index] ?? Number.NaN)).join(', ') : pending

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fine-tuning gains in distribution and loses under shift"
      caption={`The pretrained encoder and the target direction $w$ are those of the figure in the note on fine-tuning (angle $\\gamma$ outside the pretrained span). Here the $n$ labelled training inputs lie in a ${SPAN_DIM}-dimensional subspace $S$ of the ${INPUT_DIM}-dimensional input space, chosen to contain the direction $u_4$ that pretraining missed, so fine-tuning can learn it. A test input at shift $s$ is a standard Gaussian in $S$ plus $s$ times a standard Gaussian in the ${INPUT_DIM - SPAN_DIM} directions orthogonal to $S$, labelled by the sign along $w$ as before. Each route trains with SGD (momentum 0.9); WiSE-FT averages the parameters of the probe model and of the model fine-tuned from it. Fine-tuning changes the encoder only inside $S$ (readout), so shifted inputs meet unchanged features and a head fitted to changed ones: its accuracy falls below the probe's between $s = 1$ and $s = 1.5$, and its calibration error rises. The probe's accuracy rises with $s$ because the shifted inputs carry more of $u_0$ and $u_1$, which its features read. Drag the vertical line on the accuracy panel to read the values at one shift.`}
      controls={
        <>
          <NumberField
            label="angle $\gamma$ of the target outside the pretrained span (degrees)"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={90}
            ladder={[0, 20, 45]}
          />
          <NumberField
            label="labelled training examples $n$"
            value={labels}
            onChange={(v) => set({ labels: v })}
            min={8}
            max={1024}
            integer
            ladder={[32, 64, 256]}
          />
          <NumberField
            label="SGD step size"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={1}
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="training steps per route"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={1000}
            integer
            ladder={[50, 200, 400]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <NumberField
            label="shift $s$ to read"
            value={at}
            onChange={(v) => set({ at: v })}
            min={0}
            max={MAX_SHIFT}
            step={STEP}
          />
        </>
      }
      readouts={[
        { label: 'accuracy at $s$: probe, fine-tune, probe then fine-tune, WiSE-FT', value: row('accuracy') },
        { label: 'calibration error at $s$, same order', value: row('ece') },
        {
          label: 'change of the encoder by fine-tuning, inside $S$ and outside $S$',
          value: run
            ? `${formatNumber(run.featureChange.inside)}, ${formatNumber(run.featureChange.outside)}`
            : pending,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={480 / 300}
          narrowAspect={360 / 280}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={at}
              onChange={(x) => set({ at: Math.min(MAX_SHIFT, Math.max(0, Math.round(x / STEP) * STEP)) })}
              min={0}
              max={MAX_SHIFT}
              step={STEP}
              label="s"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={480 / 300} narrowAspect={360 / 280} build={buildEce} />
      </div>
    </FigureFrame>
  )
}
