import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { dtw, lbKeogh } from 'omai-engine/signal'
import { maximumFilter, minimumFilter } from 'omai-engine/signal/image'
import { toFlat } from 'omai-engine/tensor'

const N = 40
const INDEX = Array.from({ length: N }, (_, i) => i)

/** Two versions of the same shape, one warped in time: b(t) = a(t + warp·sin(πt)). */
function pair(warp: number) {
  const shape = (u: number) => Math.sin(2 * Math.PI * u) + 0.6 * Math.exp(-(((u - 0.7) / 0.06) ** 2))
  const a = INDEX.map((i) => shape(i / (N - 1)))
  const b = INDEX.map((i) => {
    const u = i / (N - 1)
    return shape(Math.min(1, Math.max(0, u + warp * Math.sin(Math.PI * u))))
  })
  return { a, b }
}

/** DTW with squared pointwise cost (a_i − b_j)², distance √D(n, m), within a Sakoe–Chiba band of half-width r. */
const squaredDtw = (a: number[], b: number[], r?: number) =>
  dtw(a, b, { cost: 'squared', stepPattern: 'symmetric1', ...(r === undefined ? {} : { window: r }) })

export function DtwAlignment() {
  const t = useTokens()
  const { values, set } = useParams({ warp: 0.12, r: 6 })

  const res = useMemo(() => {
    const { a, b } = pair(values.warp)
    const full = squaredDtw(a, b)
    const windowed = squaredDtw(a, b, values.r)
    // LB_Keogh: the envelope of b over |k − i| ≤ r (clipped at the ends) and a's excursions outside it.
    const upper = Array.from(toFlat(maximumFilter(b, 2 * values.r + 1, { mode: 'nearest' })))
    const lower = Array.from(toFlat(minimumFilter(b, 2 * values.r + 1, { mode: 'nearest' })))
    const lb = lbKeogh(a, b, values.r)
    const euclid = Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0))
    // Pointwise cost (a_i − b_j)² as −log₁₀, so cheap matches are dark and the valley the path follows stands out.
    const z = INDEX.map((j) => INDEX.map((i) => -Math.log10((a[i] - b[j]) ** 2 + 1e-3)))
    const path = windowed.index1.map((i, k): [number, number] => [i, windowed.index2[k]])
    return { a, b, full, windowed, path, upper, lower, lb, euclid, z }
  }, [values.warp, values.r])

  const surface = useMemo(
    () =>
      heatmap(res.z, { x: INDEX, y: INDEX, smooth: 'cells', ramp: palette.sequential, label: '$-\\log_{10}$ cost' }),
    [res.z],
  )
  const buildCost = useCallback(
    (fig: Figure) => {
      const above = INDEX.filter((i) => i + values.r < N)
      const below = INDEX.filter((i) => i - values.r >= 0)
      return cartesian(
        [
          surface,
          lines([
            { name: 'warping path', x: res.path.map((p) => p[0]), y: res.path.map((p) => p[1]), colour: t.fg },
            { name: 'window edge', x: above, y: above.map((i) => i + values.r), colour: t.tab2 },
            { name: 'window edge', x: below, y: below.map((i) => i - values.r), colour: t.tab2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$i$ (series $a$)', limits: [-0.5, N - 0.5] },
          y: { label: '$j$ (series $b$)', limits: [-0.5, N - 0.5] },
        },
      )
    },
    [surface, res.path, values.r, t],
  )

  // Alignment: draw b shifted down by 3 and join the points the path matches.
  const shift = 3
  const pairRange = useHeldRange(fitRange([...res.a, ...res.b.map((v) => v - shift)], [0, 1], 0.04))
  const envelopeRange = useHeldRange(fitRange([...res.a, ...res.upper, ...res.lower], [0, 1], 0.04))
  const buildPair = useCallback(
    (fig: Figure) => {
      const links = res.path
        .filter((_, k) => k % 2 === 0)
        .map(([i, j]) => ({ from: [i, res.a[i]] as const, to: [j, res.b[j] - shift] as const }))
      return cartesian(
        [
          segments(links, { colour: t.muted, width: 1 }),
          lines([
            { name: '$a$', x: INDEX, y: res.a, colour: t.tab0 },
            { name: '$b$ (shifted down)', x: INDEX, y: res.b.map((v) => v - shift), colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { show: false, limits: [0, N - 1] }, y: { show: false, limits: pairRange } },
      )
    },
    [res, t, pairRange],
  )
  const buildEnvelope = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'envelope of $b$', x: INDEX, y: res.upper, colour: t.tab1, dash: 'dashed' },
            { name: 'envelope of $b$', x: INDEX, y: res.lower, colour: t.tab1, dash: 'dashed' },
            { name: '$a$', x: INDEX, y: res.a, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { show: false, limits: [0, N - 1] }, y: { show: false, limits: envelopeRange } },
      ),
    [res, t, envelopeRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Warping one series onto another"
      controls={
        <>
          <NumberField
            label="amount of warping"
            value={values.warp}
            onChange={(v) => set({ warp: v })}
            min={0}
            max={0.25}
            step={0.01}
          />
          <NumberField
            label="window half-width $r$"
            value={values.r}
            onChange={(v) => set({ r: v })}
            min={0}
            max={N - 1}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Euclidean', value: formatNumber(res.euclid) },
        { label: 'DTW, no window', value: formatNumber(res.full.distance) },
        { label: 'DTW, window $r$', value: formatNumber(res.windowed.distance) },
        { label: 'LB_Keogh, window $r$', value: formatNumber(res.lb) },
      ]}
      caption="Series $b$ is series $a$ with its time axis bent. Left: the cost of matching $a_i$ with $b_j$ (log scale, dark = cheap), the optimal warping path, and the Sakoe–Chiba window of half-width $r$ that the path must stay within. Right, top: the matched points joined. Right, bottom: LB_Keogh wraps $b$ in an envelope $r$ steps wide and charges $a$ only where it leaves the envelope, a cheap lower bound on the windowed DTW distance. A window of 0 forces the diagonal path, which is the Euclidean distance."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1} build={buildCost} />
        <div className="min-w-0 space-y-3">
          <ResponsiveChart aspect={350 / 170} build={buildPair} />
          <ResponsiveChart aspect={350 / 170} build={buildEnvelope} />
        </div>
      </div>
    </FigureFrame>
  )
}
