import { type ReactNode, useCallback, useEffect, useMemo, useRef } from 'react'
import { Button } from '@/components/ui/button'
import { det, pinv, svd, svdvals } from 'omai-engine/numerics/linalg'
import { key, normal } from 'omai-engine/random'
import { add, item, matmul, mean, mul, sub, sum, toArray, toFlat, transpose } from 'omai-engine/tensor'
import { cartesian, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'

type Vec2 = [number, number]
type Mat2 = [Vec2, Vec2]
type Build = 'entries' | 'stretch'

const BUILDS: { value: Build; label: string }[] = [
  { value: 'entries', label: 'entries' },
  { value: 'stretch', label: 'rotate · stretch · rotate' },
]

const ENTRY_STEP = 0.05
const R = 3
const RANGE: [number, number] = [-R, R]
/** Singular values below this fraction of the largest count as zero: the matrix has no inverse. */
const RANK_TOL = 1e-6

const PARTS = ['stem', 'top bar', 'middle bar']

/** A filled letter F, centred on the origin, as points labelled by the part they belong to. */
const LETTER: { p: Vec2; part: number }[] = (() => {
  const rects: [number, number, number, number, number][] = [
    [-0.5, -0.2, -1.6, 1.6, 0],
    [-0.2, 0.6, 1.2, 1.6, 1],
    [-0.2, 0.4, 0.1, 0.5, 2],
  ]
  const out: { p: Vec2; part: number }[] = []
  for (const [x0, x1, y0, y1, part] of rects) {
    for (let x = x0; x <= x1 + 1e-9; x += 0.1) {
      for (let y = y0; y <= y1 + 1e-9; y += 0.1) out.push({ p: [x, y], part })
    }
  }
  return out
})()

/** A fixed standard-normal draw per point, scaled by the noise slider. */
const NOISE = normal(key(7), [LETTER.length, 2])
const POINTS = LETTER.map((q) => q.p)

const rotation = (deg: number): Mat2 => {
  const t = (deg * Math.PI) / 180
  return [
    [Math.cos(t), -Math.sin(t)],
    [Math.sin(t), Math.cos(t)],
  ]
}

const PRESETS: { label: string; m: Mat2 }[] = [
  { label: 'Rotation', m: rotation(40) },
  {
    label: 'Shear',
    m: [
      [1, 1],
      [0, 1],
    ],
  },
  {
    label: 'Stretch',
    m: [
      [1.6, 0],
      [0, 0.6],
    ],
  },
  {
    label: 'Nearly singular',
    m: [
      [1, 1],
      [1, 1.1],
    ],
  },
  {
    label: 'Projection',
    m: [
      [1, 0],
      [0, 0],
    ],
  },
]

const keep = chain(onGrid(ENTRY_STEP), inBox(RANGE, RANGE))
const ENTRY = { min: -2, max: 2, step: ENTRY_STEP }
const GROUPS = LETTER.map((q) => q.part)

/** One panel: the letter's points coloured by part, and arrows from the origin. */
const panel = (fig: Figure, t: Tokens, cloud: Vec2[], tips: Vec2[], legend: boolean, names?: string[]) =>
  cartesian(
    [
      // One point set per part, so each takes its palette slot.
      points(
        [t.tab0, t.tab1, t.tab2].map((colour, part) => {
          const mine = cloud.filter((_, i) => GROUPS[i] === part)
          return { name: PARTS[part], x: mine.map((p) => p[0]), y: mine.map((p) => p[1]), colour, size: 5 }
        }),
      ),
      vectorField(
        tips.map((to): { from: Vec2; to: Vec2; magnitude: number } => ({ from: [0, 0], to, magnitude: 1 })),
        { colour: t.fg, head: 9, width: 2 },
      ),
      ...(names === undefined
        ? []
        : [
            points([
              {
                x: tips.map((p) => p[0]),
                y: tips.map((p) => p[1]),
                labels: names,
                symbol: 'none',
                labelOffset: [6, -10],
              },
            ]),
          ]),
    ],
    { figure: fig, aspect: 'equal', legend, x: { limits: RANGE }, y: { limits: RANGE } },
  )

/** A panel with its title above it. */
function PanelTitle({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="min-w-0 space-y-1">
      <div className="text-center text-xs text-muted-foreground">{title}</div>
      {children}
    </div>
  )
}

/**
 * Points x, their images y = A x (optionally with measurement noise), and the recovery A⁻¹ y. The recovery lands back
 * on x exactly when A is invertible and y is exact. A singular A has no inverse; the pseudoinverse A⁺ then gives the
 * closest recovery, which collapses onto a line: the lost direction cannot be restored.
 */
export function RoundTrip() {
  const { values: state, set } = useParams({
    build: 'entries' as Build,
    a: 1.2,
    b: 0.6,
    c: -0.3,
    d: 0.9,
    inner: 0,
    s1: 1.5,
    s2: 0.6,
    outer: 30,
    noise: 0,
  })
  const t = useTokens()
  const build = state.build

  const m: Mat2 = useMemo(() => {
    if (build === 'entries') {
      return [
        [state.a, state.b],
        [state.c, state.d],
      ]
    }
    const scale: Mat2 = [
      [state.s1, 0],
      [0, state.s2],
    ]
    const back = rotation(-state.inner)
    return toArray(matmul(matmul(rotation(state.outer), scale), back)) as Mat2
  }, [build, state.a, state.b, state.c, state.d, state.outer, state.inner, state.s1, state.s2])

  const setEntries = (next: Mat2) =>
    set({ build: 'entries', a: next[0][0], b: next[0][1], c: next[1][0], d: next[1][1] })

  // On a switch to the stretch controls, start them from the current matrix's SVD so the picture does not jump.
  // Rotations cannot mirror, so a matrix with det A < 0 loses its reflection here.
  const previous = useRef(build)
  useEffect(() => {
    if (previous.current === build) return
    previous.current = build
    if (build !== 'stretch') return
    const f = svd([
      [state.a, state.b],
      [state.c, state.d],
    ])
    const s = toFlat(f.s)
    const u = toArray(f.u) as number[][]
    const vh = toArray(f.vh) as number[][]
    // Angles modulo 180°, so the sign the engine gives each singular vector does not matter.
    const angle = (w: Vec2) => ((((Math.atan2(w[1], w[0]) * 180) / Math.PI) % 180) + 180) % 180
    set({
      s1: Math.max(s[0], 0.1),
      s2: s[1],
      outer: Math.round(angle([u[0][0], u[1][0]])),
      inner: Math.round(angle([vh[0][0], vh[0][1]])),
    })
  }, [build, state.a, state.b, state.c, state.d, set])

  const r = useMemo(() => {
    const s = toFlat(svdvals(m)) as Vec2
    const singular = s[1] <= RANK_TOL * Math.max(s[0], 1e-12)
    // Recovery map: A⁻¹ when invertible, else the pseudoinverse A⁺, which drops singular values below RANK_TOL σ₁.
    const recovery = pinv(m, RANK_TOL)
    const recover = (y: Vec2): Vec2 => toFlat(matmul(recovery, y)) as Vec2
    // Points as rows: y = A x for every row, plus the fixed noise draw.
    const imageRows = add(matmul(POINTS, transpose(m)), mul(state.noise, NOISE))
    const recoveredRows = matmul(imageRows, transpose(recovery))
    const images = toArray(imageRows) as Vec2[]
    const recovered = toArray(recoveredRows) as Vec2[]
    const miss = sub(recoveredRows, POINTS)
    const rms = Math.sqrt(item(mean(sum(mul(miss, miss), 1))))
    return { s, singular, recover, images, recovered, rms, det: item(det(m)) }
  }, [m, state.noise])

  const columns: Vec2[] = useMemo(
    () => [
      [m[0][0], m[1][0]],
      [m[0][1], m[1][1]],
    ],
    [m],
  )

  const buildX = useCallback(
    (fig: Figure) =>
      panel(
        fig,
        t,
        POINTS,
        [
          [1, 0],
          [0, 1],
        ],
        true,
      ),
    [t],
  )
  const buildY = useCallback(
    (fig: Figure) => panel(fig, t, r.images, columns, false, ['A e₁', 'A e₂']),
    [t, r.images, columns],
  )
  const buildBack = useCallback(
    (fig: Figure) => panel(fig, t, r.recovered, columns.map(r.recover), false),
    [t, r, columns],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Map, then invert"
      caption="The letter's points $x$ are mapped to $y = Ax$, then mapped back by the inverse. With an invertible $A$ the round trip returns every point exactly. Drag the tips of the columns $Ae_1$ and $Ae_2$ in the middle panel, or build $A$ from a rotation, two stretches and a second rotation. Pull the second stretch to zero and $A$ becomes singular: the letter collapses onto a line, no inverse exists, and the best recovery, the pseudoinverse, stays on a line. Add measurement noise to $y$ to see a nearly singular $A$ amplify small errors."
      controls={
        <>
          <Choice
            label="build A from"
            value={build}
            options={BUILDS}
            onChange={(b) => set({ build: b })}
            width="auto"
          />
          {build === 'entries' ? (
            <>
              <NumberField label="a" value={state.a} onChange={(a) => set({ a })} {...ENTRY} />
              <NumberField label="b" value={state.b} onChange={(b) => set({ b })} {...ENTRY} />
              <NumberField label="c" value={state.c} onChange={(c) => set({ c })} {...ENTRY} />
              <NumberField label="d" value={state.d} onChange={(d) => set({ d })} {...ENTRY} />
            </>
          ) : (
            <>
              <NumberField
                label="first rotation (°)"
                value={state.inner}
                onChange={(inner) => set({ inner })}
                min={0}
                max={180}
                step={1}
              />
              <NumberField
                label="stretch σ₁"
                value={state.s1}
                onChange={(s1) => set({ s1 })}
                min={0.1}
                max={2}
                step={0.05}
              />
              <NumberField
                label="stretch σ₂"
                value={state.s2}
                onChange={(s2) => set({ s2 })}
                min={0}
                max={2}
                step={0.01}
              />
              <NumberField
                label="second rotation (°)"
                value={state.outer}
                onChange={(outer) => set({ outer })}
                min={0}
                max={180}
                step={1}
              />
            </>
          )}
          <NumberField
            label="noise on y"
            value={state.noise}
            onChange={(noise) => set({ noise })}
            min={0}
            max={0.2}
            step={0.01}
          />
          <div className="flex flex-wrap gap-1.5 self-end">
            {PRESETS.map((p) => (
              <Button variant="outline" size="sm" key={p.label} onClick={() => setEntries(p.m)}>
                {p.label}
              </Button>
            ))}
          </div>
        </>
      }
      readouts={[
        { label: 'det A', value: formatNumber(r.det) },
        { label: 'σ₁, σ₂', value: `${formatNumber(r.s[0])}, ${formatNumber(r.s[1])}` },
        { label: 'condition number', value: r.singular ? '∞' : formatNumber(r.s[0] / r.s[1]) },
        { label: 'rank', value: r.singular ? (r.s[0] > RANK_TOL ? 1 : 0) : 2 },
        { label: 'recovery error (rms)', value: formatNumber(r.rms) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <PanelTitle title="x">
          <ResponsiveChart square build={buildX} />
        </PanelTitle>
        <PanelTitle title={state.noise > 0 ? 'y = Ax + noise' : 'y = Ax'}>
          <ResponsiveChart
            square
            build={buildY}
            overlay={
              <DraggablePoints
                points={columns}
                onChange={([c1, c2]) =>
                  setEntries([
                    [c1[0], c2[0]],
                    [c1[1], c2[1]],
                  ])
                }
                constrain={keep}
                colour={t.tab3}
                labels={['A e₁', 'A e₂']}
              />
            }
          />
        </PanelTitle>
        <PanelTitle title={r.singular ? 'no inverse: A⁺y, the best recovery' : 'A⁻¹y'}>
          <ResponsiveChart square build={buildBack} />
        </PanelTitle>
      </div>
    </FigureFrame>
  )
}
