import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** The circle that splits the unit disc into two halves of equal area. */
const HALF = Math.SQRT1_2
const RANGE: [number, number] = [-1.05, 1.05]

const ANGLES = toFlat(linspace(0, 2 * Math.PI, 129))
const circle = (r: number, name: string) => ({
  name,
  x: ANGLES.map((a) => r * Math.cos(a)),
  y: ANGLES.map((a) => r * Math.sin(a)),
})
const GUIDES = [circle(1, 'unit circle'), circle(HALF, 'r = 1/√2, half the area')]

type Panel = { name: string; x: number[]; y: number[]; inside: number }

function sample(n: number, radius: (u: number) => number, name: string): Panel {
  const r = new Generator(3)
  const x: number[] = []
  const y: number[] = []
  let inside = 0
  for (let i = 0; i < n; i++) {
    const rad = radius(item(r.uniform([])))
    const angle = 2 * Math.PI * item(r.uniform([]))
    x.push(rad * Math.cos(angle))
    y.push(rad * Math.sin(angle))
    if (rad <= HALF) inside++
  }
  return { name, x, y, inside: inside / n }
}

/** The same uniform angles with two radius rules: R = U crowds the centre, R = √U is uniform over the area. */
export function DiskSampler() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 1500 })
  const { naive, correct } = useMemo(
    () => ({ naive: sample(state.n, (u) => u, 'R = U'), correct: sample(state.n, Math.sqrt, 'R = √U') }),
    [state.n],
  )
  const pct = (v: number) => `${(100 * v).toFixed(1)}%`

  const panel = useCallback(
    (p: Panel) => (fig: Figure) =>
      cartesian(
        [
          points([{ name: p.name, x: p.x, y: p.y, colour: tk.tab0, size: 4 }]),
          lines(GUIDES.map((g) => ({ ...g, colour: tk.muted, width: 1 }))),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: RANGE }, y: { label: 'y', limits: RANGE } },
      ),
    [tk],
  )
  const buildNaive = useMemo(() => panel(naive), [panel, naive])
  const buildCorrect = useMemo(() => panel(correct), [panel, correct])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Uniform radius is not uniform area"
      caption="Both panels draw the angle uniformly. On the left the radius is a uniform number $U$; on the right it is $\sqrt{U}$. The inner circle, of radius $1/\sqrt{2}$, encloses exactly half of the disc's area, so a uniform sampler puts half its points inside it. $R = U$ puts $1/\sqrt{2} \approx$ 71% of its points there and crowds the centre."
      controls={
        <NumberField
          label="points"
          value={state.n}
          onChange={(n) => set({ n })}
          min={200}
          max={4000}
          step={100}
          integer
        />
      }
      readouts={[
        { label: 'inside r = 1/√2, R = U', value: pct(naive.inside) },
        { label: 'inside r = 1/√2, R = √U', value: pct(correct.inside) },
        { label: 'uniform target', value: '50%' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildNaive} />
        <ResponsiveChart square build={buildCorrect} />
      </div>
    </FigureFrame>
  )
}
