import { useCallback, useMemo, useState } from 'react'
import type { modelSelection } from 'omai-engine/learn'
import { bars, cartesian, heatmap, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Controls, Readouts, ResponsiveChart, useTokens, Select } from 'omai-render/react'
import { formatValue } from './format'
import { registerKind, registerView } from './registry'

/** The result of omai-engine `learn.modelSelection.crossValidate`. */
type CrossValidateResult = modelSelection.CrossValidateResult

export type CrossValidationPanelProps = {
  /** The result of omai-engine `crossValidate` (or the outer level of a nested search). */
  result: CrossValidateResult
  /** The metric drawn first (default: the first). */
  metric?: string
  /** Which way each metric is better, shown as a readout when given. */
  directions?: Readonly<Record<string, 'higher' | 'lower'>>
}

const ROLES = ['unused', 'train', 'test', 'validation'] as const

/** Most cells whose role is shown on hover (one hit area per cell). */
const HOVER_CELLS = 4000

/**
 * A cross-validation at a glance: the fold assignment matrix (one row per fold, fold 1 on top, one column per data
 * row; train, test, validation or unused) above the chosen metric on each fold's test rows, with its mean and ± one
 * (population) standard deviation as reference lines.
 */
export function CrossValidationPanel({ result, metric, directions }: CrossValidationPanelProps) {
  const t = useTokens()
  const names = Object.keys(result.testScores)
  const [chosen, setChosen] = useState(metric ?? names[0] ?? '')
  const shown = names.includes(chosen) ? chosen : (names[0] ?? '')
  const roles = useMemo(() => {
    let n = 0
    let validation = false
    for (const f of result.folds) {
      for (const i of f.train) n = Math.max(n, i + 1)
      for (const i of f.test) n = Math.max(n, i + 1)
      if (f.validation) {
        validation = true
        for (const i of f.validation) n = Math.max(n, i + 1)
      }
    }
    const z = result.folds.map((f) => {
      const row = new Array<number>(n).fill(0)
      for (const i of f.train) row[i] = 1
      for (const i of f.test) row[i] = 2
      if (f.validation) for (const i of f.validation) row[i] = 3
      return row
    })
    return { n, z, top: validation ? 3 : 2 }
  }, [result])
  const scores = useMemo(() => [...(result.testScores[shown] ?? [])], [result, shown])
  const mean = result.mean[shown] ?? Number.NaN
  const sd = result.std[shown] ?? Number.NaN
  const roleColours = useMemo(() => [t.axis, t.tab0, t.tab1, t.tab2], [t])

  const buildFolds = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(roles.z, {
            x: Array.from({ length: roles.n }, (_, i) => i),
            y: roles.z.map((_, f) => f + 1),
            smooth: 'cells',
            range: [0, roles.top],
            ramp: roleColours.slice(0, roles.top + 1),
            colourBar: false,
            ...(roles.n * roles.z.length <= HOVER_CELLS
              ? { cellText: (v: number, f: number, i: number) => `fold ${f + 1}, row ${i}: ${ROLES[v] ?? ''}` }
              : {}),
          }),
        ],
        { figure: fig, legend: false, x: { label: 'row' }, y: { label: 'fold', inverse: true, splitLine: false } },
      ),
    [roles, roleColours],
  )
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            scores.map((_, f) => String(f + 1)),
            [{ name: shown, values: scores, colour: t.tab1 }],
          ),
          referenceLines({ y: [{ value: mean, label: 'mean' }] }, { colour: t.fg }),
          ...(Number.isFinite(sd)
            ? [
                referenceLines(
                  {
                    y: [
                      { value: mean - sd, label: '− 1 sd' },
                      { value: mean + sd, label: '+ 1 sd' },
                    ],
                  },
                  { colour: t.muted, dash: 'dashed' as const },
                ),
              ]
            : []),
        ],
        { figure: fig, legend: false, x: { label: 'fold' }, y: { label: shown } },
      ),
    [scores, shown, mean, sd, t],
  )
  const direction = directions?.[shown]
  return (
    <div className="flex min-w-0 flex-col gap-3">
      {names.length > 1 && (
        <Controls>
          <Select label="metric" value={shown} onChange={setChosen} options={names} />
        </Controls>
      )}
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground" aria-label="roles">
        {ROLES.slice(0, roles.top + 1).map((r, k) => (
          <span key={r} className="inline-flex items-center gap-1.5">
            <span className="size-2.5 rounded-sm" style={{ background: roleColours[k] }} />
            {r}
          </span>
        ))}
      </div>
      <ResponsiveChart aspect={720 / Math.min(220, 60 + 18 * roles.z.length)} build={buildFolds} />
      <ResponsiveChart aspect={720 / 220} build={buildScores} />
      <Readouts
        items={[
          { label: 'folds', value: result.folds.length },
          { label: `mean ${shown}`, value: formatValue(mean) },
          { label: 'sd over folds', value: formatValue(sd) },
          ...(direction ? [{ label: 'direction', value: `${direction} is better` }] : []),
        ]}
      />
    </div>
  )
}

registerKind(
  'cross-validation',
  (o) => typeof o === 'object' && o !== null && 'testScores' in o && 'folds' in o && 'mean' in o && 'std' in o,
)
registerView<CrossValidateResult>({
  key: 'cross-validation/folds',
  kind: 'cross-validation',
  description: 'The fold assignment matrix above a metric on each fold, with its mean and ± one standard deviation.',
  title: (r) => `Cross-validation: ${r.folds.length} folds`,
  render: (r) => <CrossValidationPanel result={r} />,
})
