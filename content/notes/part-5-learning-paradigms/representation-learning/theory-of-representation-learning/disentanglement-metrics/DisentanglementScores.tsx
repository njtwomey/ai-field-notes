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
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { type EncoderMode, METRICS, type MetricsInput, type MetricsResult } from '../_shared/disentanglement-metrics'

/** Encoder angles in degrees: 0 to 90 in steps of 7.5, so 45 is on the grid. */
const DEGREES = Array.from({ length: 13 }, (_, i) => i * 7.5)
const ANGLES = DEGREES.map((d) => (d * Math.PI) / 180)

const MODES: { value: EncoderMode; label: string }[] = [
  { value: 'rotate', label: 'rotate factors 1 and 2' },
  { value: 'split', label: 'split factor 1 over two coordinates' },
  { value: 'drop', label: 'lose factor 3' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Six disentanglement scores of a synthetic encoder as one of three defects grows with the angle alpha: a rotation of
 * two factors, a factor split over two coordinates, or a factor replaced by noise.
 */
export function DisentanglementScores() {
  const t = useTokens()
  const { values, set } = useParams({ mode: 'rotate' as EncoderMode, angle: 30, seed: 1 })
  const { mode, angle, seed } = values

  const stages = useMemo(() => {
    const input: MetricsInput = { mode, angles: ANGLES, seed }
    return [
      contentStage<undefined, MetricsResult>({
        name: 'scoring the encoder',
        module: 'theory-of-representation-learning/_shared/disentanglement-metrics',
        fn: 'metrics',
        input: () => input,
      }),
    ]
  }, [mode, seed])
  const job = useJob<MetricsResult>({ stages, inputs: [mode, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5], [t])
  const at = Math.max(0, Math.min(DEGREES.length - 1, Math.round(angle / 7.5)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            result
              ? METRICS.map((m, i) => ({
                  name: m,
                  x: DEGREES,
                  y: result.scores[m],
                  colour: colours[i],
                  width: 2,
                  markers: true,
                  opacity: stale ? 0.4 : 1,
                }))
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: 'encoder angle $\\alpha$ (degrees)', limits: [0, 90] },
          y: { label: 'score', limits: [0, 1.05] },
        },
      ),
    [colours, result, stale],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What each disentanglement score notices"
      caption={`Three factors, each with 10 equally likely levels in [−1, 1], are encoded with Gaussian noise of standard deviation 0.05. Rotate: the first two code coordinates are the first two factors rotated by $\\alpha$. Split: the first factor $v_1$ is written as $\\cos\\alpha \\, v_1$ and $\\sin\\alpha \\, v_1$ on two coordinates. Lose: the third coordinate is $\\cos\\alpha \\, v_3$ plus $\\sin\\alpha$ times noise of the same spread, for the third factor $v_3$. Each score is computed at every angle from the same draws, with 1,500 codes for MIG, DCI and SAP, 400 votes of 50 codes for the FactorVAE score and 500 averages of 16 pairs for the BetaVAE score. The BetaVAE and FactorVAE scores notice the rotation only at 45°, where the two factors become indistinguishable, and never notice the split. The BetaVAE score stays at 1 when a factor is lost, while the FactorVAE score falls to about 0.8. MIG, SAP and DCI completeness fall for both the rotation and the split; DCI disentanglement falls for the rotation and hardly for the split. Drag the vertical line to read the scores at one angle.${
        stale ? ` (Scoring: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The run failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice label="encoder defect" value={mode} options={MODES} onChange={(v) => set({ mode: v })} width="auto" />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'angle $\\alpha$', value: `${DEGREES[at]}°` },
        ...METRICS.map((m) => ({ label: m, value: result ? formatNumber(result.scores[m][at]) : '—' })),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.1}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab6}
            axis="x"
            value={DEGREES[at]}
            onChange={(v) => set({ angle: Math.max(0, Math.min(90, Math.round(v / 7.5) * 7.5)) })}
            min={0}
            max={90}
            step={7.5}
            label="angle α"
          />
        }
      />
    </FigureFrame>
  )
}
