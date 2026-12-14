import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fuzzyRun, membershipProfile, overlappingBlobs, partitionCoefficient, type Vec2 } from '../_shared/fuzzy'

const X_RANGE: Range = [-4, 9]
const Y_RANGE: Range = [-4, 4]
/** Positions along the line through the two centres: 0 at the first centre, 1 at the second. */
const POSITIONS = Array.from({ length: 161 }, (_, i) => -1.5 + i * 0.025)
/** Reference fuzzifiers drawn faintly in the profile. */
const REFERENCES = [1.1, 5]

/**
 * Fuzzy c-means with c = 2 on two overlapping blobs. Left: points shaded by u₁ − u₂ along the diverging ramp, the
 * starting centres as handles and the converged centres as diamonds. Right: the membership in centre 1 along the line
 * through the two centres, for the chosen m and two reference values.
 */
export function FuzzyMemberships() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ m: 2, separation: 3, seed: 1, ax: -2, ay: 2.5, bx: 7, by: 2.5 })
  const { m, separation, seed } = values
  const data = useMemo(() => overlappingBlobs(separation, seed), [separation, seed])
  const start: Vec2[] = useMemo(
    () => [
      [values.ax, values.ay],
      [values.bx, values.by],
    ],
    [values.ax, values.ay, values.bx, values.by],
  )
  const run = useMemo(() => fuzzyRun(data.points, start, m), [data, start, m])
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )
  const pc = partitionCoefficient(run.memberships)
  const ambiguous = run.memberships.filter((u) => Math.max(...u) < 0.8).length

  const buildScatter = useCallback(
    (fig: Figure) => {
      // Eleven shades from u₁ − u₂ = −1 (wholly in cluster 2) to +1 (wholly in cluster 1).
      const sets: PointSet[] = ramp.flatMap((colour, b) => {
        const idx = run.memberships.flatMap((u, i) => (Math.round((u[0] - u[1] + 1) * 5) === b ? [i] : []))
        return idx.length
          ? [
              {
                name: `$u_1 - u_2 \\approx ${formatNumber(b / 5 - 1)}$`,
                x: idx.map((i) => data.points[i][0]),
                y: idx.map((i) => data.points[i][1]),
                colour,
                size: 7,
              },
            ]
          : []
      })
      return cartesian(
        [
          points(sets),
          lines([
            {
              name: 'centre path',
              x: start.flatMap((s, j) => [s[0], run.centres[j][0], NaN]),
              y: start.flatMap((s, j) => [s[1], run.centres[j][1], NaN]),
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'converged centres',
              x: run.centres.map((c) => c[0]),
              y: run.centres.map((c) => c[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
            {
              name: 'centre labels',
              x: run.centres.map((c) => c[0]),
              y: run.centres.map((c) => c[1]),
              labels: ['1', '2'],
              labelOffset: [6, -12],
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      )
    },
    [ramp, run, data, start, t],
  )

  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...REFERENCES.map((r, j) => ({
              name: `$m = ${r}$`,
              x: POSITIONS,
              y: membershipProfile(run.centres, r, POSITIONS),
              colour: t.muted,
              width: 1.5,
              dash: (j === 0 ? 'dashed' : 'dotted') as 'dashed' | 'dotted',
            })),
            {
              name: `$m = ${formatNumber(m)}$`,
              x: POSITIONS,
              y: membershipProfile(run.centres, m, POSITIONS),
              colour: t.tab0,
              width: 2.5,
            },
            {
              name: 'equal membership',
              x: [POSITIONS[0], POSITIONS[POSITIONS.length - 1]],
              y: [0.5, 0.5],
              colour: t.muted,
              width: 1,
            },
          ]),
          points([{ name: 'centres', x: [0, 1], y: [1, 0], colour: t.fg, symbol: 'diamond', size: 14 }]),
        ],
        {
          figure: fig,
          x: {
            label: 'position on the line between the centres',
            limits: [POSITIONS[0], POSITIONS[POSITIONS.length - 1]],
          },
          y: { label: 'membership $u_1$', limits: [0, 1] },
        },
      ),
    [run, m, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fuzzy memberships and the fuzzifier"
      caption="Left: two unit-variance blobs of 60 points, shaded from blue (wholly in cluster 2) through pale (shared equally) to red (wholly in cluster 1). Drag the two orange handles to set the starting centres; the dashed grey lines lead to the centres fuzzy c-means converges to (ink diamonds). Right: the membership $u_1$ in cluster 1 of a point moved along the line through the two converged centres, with centre 1 at 0 and centre 2 at 1, for the chosen $m$ (blue) beside $m = 1.1$ (dashed grey) and $m = 5$ (dotted grey). Near $m = 1$ the membership is a step, as in $k$-means. Larger $m$ softens the step and pulls the centres towards each other. Beyond either centre the membership drifts back towards $\tfrac{1}{2}$: memberships compare distances, so a point far from both centres is shared equally."
      controls={
        <>
          <NumberField
            label="fuzzifier $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={1.05}
            max={6}
            step={0.05}
            ladder={[1.1, 1.5, 2, 3, 5]}
          />
          <NumberField
            label="blob separation"
            value={separation}
            onChange={(v) => set({ separation: v })}
            min={0}
            max={7}
            step={0.25}
            ladder={[1, 2, 3, 5]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        { label: 'steps to converge', value: String(run.steps) },
        { label: 'objective Jₘ', value: formatNumber(run.objective) },
        { label: 'partition coefficient', value: formatNumber(pc) },
        { label: 'points with max uᵢₖ < 0.8', value: String(ambiguous) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 460}
          build={buildScatter}
          overlay={
            <DraggablePoints
              points={start}
              constrain={inBox(X_RANGE, Y_RANGE)}
              colour={t.tab1}
              labels={['starting centre 1', 'starting centre 2']}
              onChange={(pts) => {
                const [a, b] = pts
                if (a && b) set({ ax: a[0], ay: a[1], bx: b[0], by: b[1] })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 460} build={buildProfile} />
      </div>
    </FigureFrame>
  )
}
