import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { brentq } from 'omai-engine/numerics/roots'
import { rootLocus, tf } from 'omai-engine/systems'
import { formatComplex, polyAdd, roots, type Complex, type Vec } from '../../_shared/control'

type Plant = {
  label: string
  num: Vec
  den: Vec
  poles: Complex[]
  zeros: Complex[]
  x: [number, number]
  y: [number, number]
  initial: number
}

const re = (...xs: number[]): Complex[] => xs.map((v) => ({ re: v, im: 0 }))

const PLANTS = {
  three: {
    label: 'K / (s(s+1)(0.2s+1))',
    num: [1],
    den: [0.2, 1.2, 1, 0],
    poles: re(0, -1, -5),
    zeros: [],
    x: [-8, 3],
    y: [-5, 5],
    initial: 0,
  },
  unstable: {
    label: 'K (s+2) / (s(s−1))',
    num: [1, 2],
    den: [1, -1, 0],
    poles: re(0, 1),
    zeros: re(-2),
    x: [-9, 3],
    y: [-4, 4],
    initial: 0.3,
  },
  lead: {
    label: 'K (s+1) / (s²(s+9))',
    num: [1, 1],
    den: [1, 9, 0, 0],
    poles: re(0, 0, -9),
    zeros: re(-1),
    x: [-11, 2],
    y: [-7, 7],
    initial: 1,
  },
} satisfies Record<string, Plant>
type PlantKey = keyof typeof PLANTS

const closedLoop = (p: Plant, k: number) =>
  polyAdd(
    p.den,
    p.num.map((c) => k * c),
  )
/** Range of log10 K swept to draw the locus and offered by the slider. */
const LOG_K: [number, number] = [-3, 3]
const maxRe = (zs: Complex[]) => Math.max(...zs.map((z) => z.re))

const PLANT_OPTIONS = (Object.keys(PLANTS) as PlantKey[]).map((value) => ({ value, label: PLANTS[value].label }))

export function RootLocus() {
  // One log10 gain per plant, so switching plant restores that plant's own gain.
  const { values, set } = useParams({
    plant: 'three' as PlantKey,
    three: PLANTS.three.initial,
    unstable: PLANTS.unstable.initial,
    lead: PLANTS.lead.initial,
  })
  const tokens = useTokens()
  const key = values.plant
  const plant: Plant = PLANTS[key]
  const setLogK = (v: number) =>
    set(key === 'three' ? { three: v } : key === 'unstable' ? { unstable: v } : { lead: v })

  // The locus: roots for a dense sweep of K, ordered along the gains so branches stay continuous.
  const locus = useMemo(() => {
    const n = 500
    const ks = Array.from({ length: n + 1 }, (_, i) => 10 ** (LOG_K[0] + ((LOG_K[1] - LOG_K[0]) * i) / n))
    const rows: Complex[][] = rootLocus(tf(plant.num, plant.den), ks).roots.map((r) =>
      r.re.map((re, j) => ({ re, im: r.im[j] ?? 0 })),
    )
    // Gain at which the loop changes stability: Brent's method on log10 K between the grid points that bracket it.
    const crossings: number[] = []
    const largestReal = (logK: number) => maxRe(roots(closedLoop(plant, 10 ** logK)))
    for (let i = 1; i <= n; i++) {
      const a = maxRe(rows[i - 1])
      const b = maxRe(rows[i])
      if (Math.sign(a) !== Math.sign(b))
        crossings.push(10 ** brentq(largestReal, Math.log10(ks[i - 1]), Math.log10(ks[i])).root)
    }
    return { ks, rows, crossings }
  }, [plant])

  const k = 10 ** values[key]
  const now = useMemo(() => roots(closedLoop(plant, k)), [plant, k])
  const stable = maxRe(now) < 0
  // The handle is the closed-loop pole with the largest real part (upper one of a pair).
  const handlePole = [...now].sort((a, b) => b.re - a.re || b.im - a.im)[0]

  // Dragging a closed-loop pole: find the nearest point on the locus and adopt its gain.
  const dragTo = ([x, y]: readonly [number, number]) => {
    let best = Infinity
    let bestK = k
    locus.rows.forEach((r, i) =>
      r.forEach((z) => {
        const d = (z.re - x) ** 2 + (z.im - y) ** 2
        if (d < best) {
          best = d
          bestK = locus.ks[i]
        }
      }),
    )
    setLogK(Math.log10(bestK))
  }

  const uniquePoles = now.filter((z) => z.im >= -1e-9)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            locus.rows[0].map((_, j) => ({
              name: 'root locus',
              x: locus.rows.map((r) => r[j].re),
              y: locus.rows.map((r) => r[j].im),
              colour: tokens.tab0,
            })),
          ),
          points([
            {
              name: 'open-loop poles',
              x: plant.poles.map((z) => z.re),
              y: plant.poles.map((z) => z.im),
              colour: tokens.tab1,
            },
            ...(plant.zeros.length
              ? [
                  {
                    name: 'open-loop zeros',
                    x: plant.zeros.map((z) => z.re),
                    y: plant.zeros.map((z) => z.im),
                    colour: tokens.tab2,
                  },
                ]
              : []),
            {
              name: 'closed-loop poles at K',
              x: now.map((z) => z.re),
              y: now.map((z) => z.im),
              colour: tokens.fg,
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'real part', limits: plant.x },
          y: { label: 'imaginary part', limits: plant.y },
        },
      ),
    [locus, plant, now, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Closed-loop poles as the gain grows"
      caption="The closed-loop poles of $1 + K G(s) = 0$ for every $K > 0$ (blue lines). They start at the open-loop poles (orange) when $K$ is small and end at the open-loop zeros (green), or run off to infinity along asymptotes. The large ink dots are the poles at the current gain; drag the amber one along the locus, or use the slider, to change $K$. The loop is stable while every pole is left of the imaginary axis. The second plant is unstable on its own and needs $K > 1$; the third shows a zero pulling two poles off the imaginary axis."
      controls={
        <>
          <Select label="open loop" value={key} options={PLANT_OPTIONS} onChange={(v) => set({ plant: v })} />
          <NumberField
            label="gain K"
            value={k}
            onChange={(v) => setLogK(Math.log10(v))}
            min={10 ** LOG_K[0]}
            max={10 ** LOG_K[1]}
            log
            ladder={GAIN_LADDER}
          />
        </>
      }
      readouts={[
        { label: 'K', value: formatNumber(k) },
        {
          label: 'closed-loop poles',
          value: uniquePoles
            .map((z) => (Math.abs(z.im) > 1e-6 ? `${formatComplex(z)} (pair)` : formatComplex(z)))
            .join(', '),
        },
        { label: 'closed loop', value: stable ? 'stable' : 'unstable' },
        {
          label: 'stability changes at K',
          value: locus.crossings.length ? locus.crossings.map((c) => formatNumber(c)).join(', ') : 'never',
        },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[handlePole.re, handlePole.im]]}
              labels={['closed-loop pole']}
              colour={tokens.tab3}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) dragTo(p)
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

/** Half-decade suggestions for the gain. */
const GAIN_LADDER = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
