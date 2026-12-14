import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { contentStage } from '@/workers/stage'
import type { Fit, Objective, Variant } from '../_shared/invariance'
import { leastSquares, OBJECTIVES, populationRisk } from '../_shared/invariance'

type Run = Fit & { objective: Objective }
const NO_RUNS: Run[] = []
const N = 500
const LABELS: Record<Objective, string> = { erm: 'ERM', irm: 'IRMv1', vrex: 'V-REx', 'group-dro': 'group DRO' }
const S_MAX = 10
const S_GRID = Array.from({ length: 101 }, (_, i) => (i * S_MAX) / 100)

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

const fmt = (v: number | undefined) => (v === undefined ? '…' : v.toFixed(2))

/**
 * Linear regression on two training environments of Arjovsky et al.'s structural model with ERM, IRMv1, V-REx and
 * group DRO: each fit's path in the plane of the two coefficients, and its risk on environments the fits never saw.
 */
export function InvariantFits() {
  const t = useTokens()
  const { values, set } = useParams({
    variant: 'spurious' as Variant,
    s1: 0.2,
    s2: 2,
    irm: 100,
    vrex: 100,
    dro: 0.01,
    steps: 1000,
    rate: 0.02,
    seed: 1,
  })
  const { variant, s1, s2, irm, vrex, dro, steps, rate, seed } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, Run[]>({
        name: 'fitting four objectives',
        module: 'domain-adaptation/_shared/invariance-runs',
        fn: 'invarianceRuns',
        input: () => ({ variant, environments: [s1, s2], n: N, steps, rate, irm, vrex, dro, seed }),
      }),
    ],
    [variant, s1, s2, steps, rate, irm, vrex, dro, seed],
  )
  const job = useJob<Run[]>({ stages, inputs: [stages] })
  const runs = useLastResult(job.phase === 'done' ? job.result : undefined, NO_RUNS)

  const colours = useMemo<Record<Objective, string>>(
    () => ({ erm: t.fg, irm: t.tab2, vrex: t.tab3, 'group-dro': t.tab4 }),
    [t],
  )
  const ols = useMemo(() => [leastSquares(s1, variant), leastSquares(s2, variant)], [s1, s2, variant])

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$\\beta_1 + \\beta_2 = 1$',
              x: [-0.2, 1.2],
              y: [1.2, -0.2],
              colour: t.muted,
              width: 1,
              dash: 'dashed' as const,
            },
            ...runs.map((r) => ({
              name: LABELS[r.objective],
              x: r.path.map((p) => p[0]),
              y: r.path.map((p) => p[1]),
              colour: colours[r.objective],
              width: 2,
            })),
          ]),
          points([
            {
              name: 'least squares in each training environment',
              x: ols.map((b) => b[0]),
              y: ols.map((b) => b[1]),
              colour: t.muted,
              size: 6,
            },
            { name: 'invariant predictor (1, 0)', x: [1], y: [0], colour: t.fg, symbol: 'diamond', size: 8 },
            ...runs.map((r) => ({
              name: `${LABELS[r.objective]}, final fit`,
              x: [r.beta[0]],
              y: [r.beta[1]],
              colour: colours[r.objective],
              size: 7,
            })),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: 'coefficient paths',
          x: { label: '$\\beta_1$ (on the cause $X_1$)', limits: [-0.2, 1.2] },
          y: { label: '$\\beta_2$ (on the effect $X_2$)', limits: [-0.2, 1.2] },
        },
      ),
    [runs, ols, colours, t],
  )

  const buildRisk = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'invariant predictor',
              x: S_GRID,
              y: S_GRID.map((s) => populationRisk([1, 0], s, variant)),
              colour: t.fg,
              width: 1,
              dash: 'dashed' as const,
            },
            ...runs.map((r) => ({
              name: LABELS[r.objective],
              x: S_GRID,
              y: S_GRID.map((s) => populationRisk(r.beta, s, variant)),
              colour: colours[r.objective],
              width: 2,
            })),
          ]),
        ],
        {
          figure: fig,
          title: 'risk in an environment with parameter $s$',
          x: { label: 'environment parameter $s$', limits: [0, S_MAX] },
          y: { label: 'mean squared error', limits: [0, variant === 'label' ? 12 : 6] },
        },
      ),
    [runs, variant, colours, t],
  )

  const clampS = (x: number) => Math.min(S_MAX, Math.max(0.05, Math.round(x * 20) / 20))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ERM, IRM, V-REx and group DRO on two environments"
      caption={`Each environment draws $X_1 \\sim \\mathcal{N}(0, a)$, $Y = X_1 + \\mathcal{N}(0, b)$ and $X_2 = Y + \\mathcal{N}(0, c)$ (${N} samples each). With the "spurious" variant $a = b = 1$ and $c = s$, so only the link from $Y$ to $X_2$ changes; with the "label" variant (Arjovsky et al.) $a = b = s$ and $c = 1$. Left: the path of $(\\beta_1, \\beta_2)$ from $(0, 0)$ under each objective (ERM ink, IRMv1 green, V-REx amber, group DRO pink), the least-squares fits of the two training environments (grey dots, on the dashed grey line $\\beta_1 + \\beta_2 = 1$) and the invariant predictor (ink diamond). Right: the population risk of each final fit in an environment with parameter $s$, in the same colours, beside that of the invariant predictor (dashed ink); drag the two vertical lines to move the training environments. ERM, IRM and V-REx are engine objectives; group DRO is a stand-in.`}
      controls={
        <>
          <Choice
            label="variant"
            value={variant}
            onChange={(v) => set({ variant: v as Variant })}
            options={[
              { value: 'spurious', label: 'spurious ($c = s$)' },
              { value: 'label', label: 'label ($a = b = s$)' },
            ]}
          />
          <NumberField
            label="$s$, environment 1"
            value={s1}
            onChange={(v) => set({ s1: v })}
            min={0.05}
            max={S_MAX}
            step={0.05}
          />
          <NumberField
            label="$s$, environment 2"
            value={s2}
            onChange={(v) => set({ s2: v })}
            min={0.05}
            max={S_MAX}
            step={0.05}
          />
          <NumberField
            label="IRM penalty weight"
            value={irm}
            onChange={(v) => set({ irm: v })}
            min={0}
            max={10000}
            step={1}
            ladder={[10, 100, 1000]}
          />
          <NumberField
            label="V-REx penalty weight"
            value={vrex}
            onChange={(v) => set({ vrex: v })}
            min={0}
            max={10000}
            step={1}
            ladder={[10, 100, 1000]}
          />
          <NumberField
            label="group DRO step size"
            value={dro}
            onChange={(v) => set({ dro: v })}
            min={0}
            max={1}
            step={0.001}
            ladder={[0.001, 0.01, 0.1]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={5000}
            step={50}
            integer
            ladder={[300, 1000, 3000]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={0.2}
            step={0.001}
            ladder={[0.005, 0.02, 0.05]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={OBJECTIVES.map((o) => {
        const r = runs.find((x) => x.objective === o)
        return {
          label: `${LABELS[o]}: (β₁, β₂), risk at s = ${S_MAX}`,
          value: r ? `(${fmt(r.beta[0])}, ${fmt(r.beta[1])}), ${fmt(populationRisk(r.beta, S_MAX, variant))}` : '…',
        }
      })}
    >
      <div className="grid gap-2 sm:grid-cols-2">
        <ResponsiveChart square build={buildPlane} />
        <ResponsiveChart
          square
          build={buildRisk}
          overlay={
            <>
              <DraggableLine
                colour={t.tab0}
                axis="x"
                value={s1}
                onChange={(x) => set({ s1: clampS(x) })}
                min={0.05}
                max={S_MAX}
                step={0.05}
                label="env 1"
              />
              <DraggableLine
                colour={t.tab0}
                axis="x"
                value={s2}
                onChange={(x) => set({ s2: clampS(x) })}
                min={0.05}
                max={S_MAX}
                step={0.05}
                label="env 2"
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
