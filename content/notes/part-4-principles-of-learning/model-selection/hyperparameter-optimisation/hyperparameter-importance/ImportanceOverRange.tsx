import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { quantile } from 'omai-engine/stats'
import palette from '@design/palette.json'
import { tableAnova } from '../_shared/fanova'
import { ReadoutGroups } from '../_shared/ReadoutGroups'
import { SVM_TABLES } from '../_shared/svmSurface'

/** The tabulated surface: rows are log10 C, columns log10 gamma, values the cross-validated error. */
const LOG_C = [...SVM_TABLES.logC]
const LOG_GAMMA = [...SVM_TABLES.logGamma]
const ERROR = SVM_TABLES.tasks[0].error.map((row) => [...row])
const STEP = 0.25
const HALF = STEP / 2
/** A corner moves on the grid's quarter steps, inside the box. */
const CORNER = chain(onGrid(STEP, STEP), inBox([-3, 2], [-2, 3]))

/** The grid indices from lo to hi on one axis, at least two of them. */
function span(values: number[], lo: number, hi: number) {
  const index = (v: number) =>
    values.reduce((best, x, i) => (Math.abs(x - v) < Math.abs(values[best] - v) ? i : best), 0)
  let [a, b] = [index(Math.min(lo, hi)), index(Math.max(lo, hi))]
  if (a === b) [a, b] = b < values.length - 1 ? [a, b + 1] : [a - 1, b]
  return Array.from({ length: b - a + 1 }, (_, k) => a + k)
}

/** Functional ANOVA of the SVM error surface inside a draggable box of the hyperparameter grid. */
export function ImportanceOverRange() {
  const t = useTokens()
  const { values, set } = useParams({ gLo: -3, cLo: -2, gHi: 2, cHi: 3, cap: false as boolean })
  const { gLo, gHi, cLo, cHi, cap } = values
  const surface = useMemo(
    () =>
      heatmap(ERROR, {
        x: LOG_GAMMA,
        y: LOG_C,
        smooth: 'cells',
        ramp: palette.sequential,
        label: 'validation error',
      }),
    [],
  )

  const result = useMemo(() => {
    const rows = span(LOG_C, cLo, cHi)
    const cols = span(LOG_GAMMA, gLo, gHi)
    const raw = rows.map((i) => cols.map((j) => ERROR[i][j]))
    const ceiling = cap ? quantile(raw.flat(), 0.25) : Infinity
    const table = raw.map((row) => row.map((v) => Math.min(v, ceiling)))
    return {
      cs: rows.map((i) => LOG_C[i]),
      gs: cols.map((j) => LOG_GAMMA[j]),
      r: tableAnova(table),
      ceiling,
      best: Math.min(...raw.flat()),
    }
  }, [gLo, gHi, cLo, cHi, cap])

  const { cs, gs, r } = result
  const [x0, x1] = [gs[0] - HALF, gs[gs.length - 1] + HALF]
  const [y0, y1] = [cs[0] - HALF, cs[cs.length - 1] + HALF]

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian([surface, lines([{ x: [x0, x1, x1, x0, x0], y: [y0, y0, y1, y1, y0], colour: t.fg, width: 2 }])], {
        figure: fig,
        title: 'validation error over the grid',
        aspect: 'equal',
        x: { label: 'log₁₀ γ', limits: [-3.125, 2.125] },
        y: { label: 'log₁₀ C', limits: [-2.125, 3.125] },
      }),
    [surface, x0, x1, y0, y1, t],
  )
  const buildMarginals = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log₁₀ C', x: cs, y: r.main[0].marginal, colour: t.tab0, width: 2, markers: true },
            { name: 'log₁₀ γ', x: gs, y: r.main[1].marginal, colour: t.tab1, width: 2, markers: true },
          ]),
        ],
        {
          figure: fig,
          title: 'marginal error inside the box',
          x: { label: 'log₁₀ value of the hyperparameter', limits: [-3.125, 3.125] },
          y: { label: 'mean validation error', limits: [0, 0.5] },
        },
      ),
    [cs, gs, r, t],
  )

  const percent = (v: number) => `${(100 * v).toFixed(1)}%`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hyperparameter importance depends on the range"
      caption="Left: the cross-validated error of an RBF support vector machine on two iris classes, tabulated on a 21 × 21 grid of log₁₀ C and log₁₀ γ. Drag the two corners of the box to choose the range over which importance is measured. Right: the marginal error of each hyperparameter, averaged over the other inside the box. The readouts give the fraction of the variance of the error inside the box explained by each main effect and by the interaction, from the exact functional ANOVA of the table. Over the whole grid the cliff at large γ dominates and γ explains 95%. Drag the upper γ corner to 0 to remove the cliff, or cap the error at its 25% quantile to measure importance among good settings only: the diagonal valley then makes the interaction the largest term."
      controls={<Toggle label="cap at the 25% quantile" value={cap} onChange={(v) => set({ cap: v })} />}
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart
            className="min-w-0"
            square
            build={buildGrid}
            overlay={
              <>
                <DraggablePoints
                  points={[[gLo, cLo]]}
                  constrain={CORNER}
                  colour={t.fg}
                  labels={['corner']}
                  onChange={(p) => p[0] && set({ gLo: p[0][0], cLo: p[0][1] })}
                />
                <DraggablePoints
                  points={[[gHi, cHi]]}
                  constrain={CORNER}
                  colour={t.fg}
                  labels={['corner']}
                  onChange={(p) => p[0] && set({ gHi: p[0][0], cHi: p[0][1] })}
                />
              </>
            }
          />
          <ResponsiveChart className="min-w-0" aspect={1} narrowAspect={1.2} build={buildMarginals} />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'importance',
              items: [
                { label: 'log₁₀ C', value: percent(r.main[0].fraction) },
                { label: 'log₁₀ γ', value: percent(r.main[1].fraction) },
                { label: 'interaction', value: percent(r.interaction) },
              ],
            },
            {
              title: 'box',
              items: [
                { label: 'grid points', value: `${cs.length} × ${gs.length}` },
                { label: 'mean error', value: formatNumber(r.mean) },
                { label: 'best error', value: formatNumber(result.best) },
                ...(cap ? [{ label: 'cap', value: formatNumber(result.ceiling) }] : []),
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
