import { useCallback, useMemo } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { COLUMN_NAMES, GROUP_OF_COLUMN, GROUPED_FEATURES, groupedPaths } from '../_shared/groupedDesign'
import { nearest } from '../_shared/features'

/** Colour of each feature's group: A, B, C, x₁ in palette slots; the two noise features muted. */
const groupColour = (t: Tokens, g: number) => [t.tab0, t.tab1, t.tab2, t.tab3][g] ?? t.muted

/** Groups with every column nonzero, and groups with some but not all columns nonzero, at penalty index k. */
function groupStatus(coef: number[][], k: number) {
  const full: string[] = []
  const partial: string[] = []
  GROUPED_FEATURES.forEach((f, g) => {
    const cols = GROUP_OF_COLUMN.flatMap((h, j) => (h === g ? [coef[j][k]] : []))
    const nonzero = cols.filter((v) => v !== 0).length
    if (nonzero === cols.length) full.push(f.name)
    else if (nonzero > 0) partial.push(`${f.name} (${nonzero} of ${cols.length})`)
  })
  return { full, partial }
}

/**
 * Group-lasso and lasso paths on one grouped problem, over a shared penalty grid: the group lasso moves every dummy
 * column of a categorical feature in or out together; the lasso picks columns one at a time.
 */
export function GroupLassoPaths() {
  const t = useTokens()
  const { values, set } = useParams({ n: 120, noise: 0.8, index: 20 })
  const paths = useMemo(() => groupedPaths(values.n, values.noise, 0), [values.n, values.noise])
  const logs = useMemo(() => paths.alphas.map(Math.log10), [paths])
  const last = logs.length - 1
  const k = Math.min(values.index, last)
  const xLimits: [number, number] = [logs[last], logs[0]]
  const yLimits = useMemo(
    () => niceRange(padRange(extentOf([...paths.group.flat(), ...paths.lasso.flat()]) ?? [-1, 1], 0.04)),
    [paths],
  )

  const curvesOf = useCallback(
    (coef: number[][]): Curve[] =>
      COLUMN_NAMES.map((_, j) => {
        const g = GROUP_OF_COLUMN[j]
        const noise = g > 3
        return {
          name: noise ? '$x_2, x_3$ (no effect)' : g < 3 ? `${GROUPED_FEATURES[g].name} dummies` : '$x_1$',
          x: logs,
          y: coef[j],
          colour: groupColour(t, g),
          ...(noise ? { width: 1, opacity: 0.7 } : {}),
        }
      }),
    [logs, t],
  )

  const builder = useCallback(
    (coef: number[][]) => (fig: Figure) =>
      cartesian([lines(curvesOf(coef))], {
        figure: fig,
        x: { label: '$\\log_{10} \\alpha$', limits: xLimits },
        y: { label: 'coefficient', limits: [yLimits[0], yLimits[1]] },
      }),
    [curvesOf, xLimits, yLimits],
  )
  const buildGroup = useMemo(() => builder(paths.group), [builder, paths])
  const buildLasso = useMemo(() => builder(paths.lasso), [builder, paths])

  const group = groupStatus(paths.group, k)
  const lasso = groupStatus(paths.lasso, k)
  const line = (
    <DraggableLine
      colour={t.tab4}
      axis="x"
      value={logs[k]}
      onChange={(x) => set({ index: nearest(logs, x) })}
      min={xLimits[0]}
      max={xLimits[1]}
      label="$\alpha$"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Whole groups against single columns"
      caption="One regression with three categorical features one-hot encoded against their first level (A with 4 levels, B with 3, C with 5) and three continuous features. A, C and $x_1$ have effects; B, $x_2$ and $x_3$ do not. Left: the group-lasso path with weights $\sqrt{p_g}$; right: the lasso path on the same penalty grid. Drag the vertical line in either panel to move $\alpha$. The group lasso brings every dummy column of a feature into the model at the same $\alpha$. The lasso admits columns one at a time, so over long stretches of the path it keeps some levels of A or C and sets the others equal to the reference level."
      controls={
        <>
          <NumberField
            label="rows $n$"
            integer
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={1000}
            step={1}
            ladder={[40, 80, 120, 250, 500, 1000]}
          />
          <NumberField
            label="noise $\sigma$"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={3}
            step={0.1}
          />
          <NumberField
            label="penalty $\alpha$"
            integer
            value={k}
            onChange={(v) => set({ index: v })}
            min={0}
            max={last}
            step={1}
            format={(i) => formatNumber(paths.alphas[i])}
            draftText={(i) => String(paths.alphas[i])}
            parse={(s) => {
              const v = Number(s)
              return s.trim() === '' || !(v > 0) ? null : nearest(logs, Math.log10(v))
            }}
          />
        </>
      }
      readouts={[
        { label: 'group lasso: features in', value: group.full.join(', ') || 'none' },
        { label: 'lasso: features fully in', value: lasso.full.join(', ') || 'none' },
        { label: 'lasso: features partly in', value: lasso.partial.join(', ') || 'none' },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="min-w-0">
          <p className="mb-1 text-sm text-muted-foreground">group lasso</p>
          <ResponsiveChart aspect={360 / 280} build={buildGroup} overlay={line} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-sm text-muted-foreground">lasso</p>
          <ResponsiveChart aspect={360 / 280} build={buildLasso} overlay={line} />
        </div>
      </div>
    </FigureFrame>
  )
}
