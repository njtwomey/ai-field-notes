import { useCallback, useMemo } from 'react'
import { cartesian, columns, lines, points, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { bareChart, colouredNodes, divergingColour, edgeCurve } from '../../_shared/graph-drawing'
import { EDGES, EIGENVALUES, graphFourier, inverseGraphFourier, N, POSITIONS } from '../_shared/sensorGraph'

const LAMBDA_MAX = EIGENVALUES[N - 1]
// A smooth signal over the layout: slow waves in x and y.
const CLEAN = POSITIONS.map(([x, y]) => Math.cos((Math.PI * x) / 5) + 0.5 * Math.cos((Math.PI * y) / 4))
const CLEAN_HAT = graphFourier(CLEAN)
const GRID = Array.from({ length: 161 }, (_, i) => (i / 160) * (LAMBDA_MAX + 0.4))
const GRAPH_RANGE = { x: [-0.6, 5.6] as [number, number], y: [-0.6, 4.6] as [number, number] }
const EDGE_CURVE = edgeCurve(POSITIONS, EDGES)
const LAMBDA_LIMITS: [number, number] = [-0.2, LAMBDA_MAX + 0.4]
/** Panels 250 px high at a half-page width. */
const ASPECT = 352 / 250
const rms = (a: readonly number[], b: readonly number[]) =>
  Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length)

type Kind = 'ideal' | 'heat'
const KINDS: { value: Kind; label: string }[] = [
  { value: 'ideal', label: 'ideal low-pass $1[\\lambda \\le \\lambda_c]$' },
  { value: 'heat', label: 'heat kernel $\\exp(-\\lambda/\\lambda_c)$' },
]
const gain = (kind: Kind, cutoff: number, lambda: number) =>
  kind === 'ideal' ? (lambda <= cutoff ? 1 : 0) : Math.exp(-lambda / cutoff)
const snapCutoff = (x: number) => Math.max(0.05, Math.min(7.5, Math.round(x * 20) / 20))

/** Bars of width 0.05 at the eigenvalues (neighbouring eigenvalues may be closer than a bar). */
const bars = (heights: readonly number[], name: string, colour: string, opacity: number) => ({
  x: EIGENVALUES,
  height: heights,
  width: 0.05,
  name,
  colour,
  opacity,
})

/**
 * Denoising a graph signal by a spectral filter: transform with the Laplacian eigenvectors, multiply each coefficient
 * by a gain g(λ), transform back.
 */
export function LowPassFilter() {
  const { values, set } = useParams({ noise: 0.5, seed: 1, kind: 'ideal' as Kind, cutoff: 1 })
  const { noise, seed, kind, cutoff } = values
  const t = useTokens()
  const noisy = useMemo(() => {
    const e = toFlat(new Generator(keyFromPath(0, `gnn-foundations/low-pass/${seed}`)).normal([N]))
    return CLEAN.map((v, i) => v + noise * e[i])
  }, [noise, seed])
  const noisyHat = useMemo(() => graphFourier(noisy), [noisy])
  const { filteredHat, filtered, kept } = useMemo(() => {
    const gains = EIGENVALUES.map((l) => gain(kind, cutoff, l))
    const hat = noisyHat.map((c, k) => gains[k] * c)
    return { filteredHat: hat, filtered: inverseGraphFourier(hat), kept: gains.reduce((s, g) => s + g, 0) }
  }, [noisyHat, kind, cutoff])
  const coefficientTop = useHeldRange(
    fitRange([0, ...noisyHat.map(Math.abs), ...CLEAN_HAT.map(Math.abs)], [0, 1]),
    `${noise}/${seed}`,
  )[1]

  const bound = 2
  const signalChart = useCallback(
    (x: readonly number[], title: string) => (fig: Figure) =>
      bareChart(
        fig,
        [
          lines([{ name: 'edges', ...EDGE_CURVE, colour: t.muted, width: 1.5 }]),
          points(
            colouredNodes(
              POSITIONS,
              x.map((v) => divergingColour(t.mode, (v / bound + 1) / 2)),
              { name: 'node', size: 13 },
            ),
          ),
        ],
        GRAPH_RANGE,
        { title },
      ),
    [t],
  )
  const buildNoisy = useMemo(() => signalChart(noisy, 'noisy signal x'), [signalChart, noisy])
  const buildFiltered = useMemo(
    () => signalChart(filtered, 'filtered signal $U g(\\Lambda) U^\\top x$'),
    [signalChart, filtered],
  )
  const buildCoefficients = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            bars(noisyHat.map(Math.abs), 'noisy', t.muted, 0.8),
            bars(filteredHat.map(Math.abs), 'filtered', t.tab0, 0.9),
          ]),
          points([{ name: 'clean', x: EIGENVALUES, y: CLEAN_HAT.map(Math.abs), colour: t.fg, size: 5 }]),
        ],
        {
          figure: fig,
          title: 'graph Fourier coefficients',
          x: { label: 'eigenvalue $\\lambda$', limits: LAMBDA_LIMITS },
          y: { label: '$|\\hat{x}_k|$', limits: [0, coefficientTop] },
        },
      ),
    [noisyHat, filteredHat, coefficientTop, t],
  )
  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$g(\\lambda)$', x: GRID, y: GRID.map((l) => gain(kind, cutoff, l)), colour: t.tab0 }]),
          rug(EIGENVALUES, { colour: t.muted }),
        ],
        {
          figure: fig,
          title: 'filter gain',
          x: { label: 'eigenvalue $\\lambda$', limits: LAMBDA_LIMITS },
          y: { label: 'gain $g(\\lambda)$', limits: [-0.05, 1.1] },
        },
      ),
    [kind, cutoff, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Low-pass filtering a graph signal"
      controls={
        <>
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="noise draw"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <Select label="filter" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="cut-off $\lambda_c$"
            value={cutoff}
            onChange={(v) => set({ cutoff: snapCutoff(v) })}
            min={0.05}
            max={7.5}
            step={0.05}
          />
        </>
      }
      caption={`A smooth signal on the ${N}-node graph plus Gaussian noise of standard deviation $\\sigma$ (top left). The filter computes the graph Fourier coefficients $\\hat{x} = U^\\top x$, multiplies coefficient $k$ by the gain $g(\\lambda_k)$, and transforms back (top right). Bottom left: the size of each coefficient at its eigenvalue, for the noisy signal (grey), after filtering (blue) and for the clean signal (ink dots). The clean signal's energy sits almost entirely in the two lowest non-constant frequencies; the noise spreads evenly over all ${N}. Bottom right: the gain; drag the vertical line to move the cut-off $\\lambda_c$. A cut-off just above the smooth part removes most of the noise; a cut-off of 0 keeps only the mean, and one beyond the largest eigenvalue keeps everything.`}
      readouts={[
        { label: 'RMS error, noisy signal', value: formatNumber(Number(rms(noisy, CLEAN).toPrecision(3))) },
        { label: 'RMS error, filtered', value: formatNumber(Number(rms(filtered, CLEAN).toPrecision(3))) },
        { label: 'frequencies kept (sum of gains)', value: `${formatNumber(Number(kept.toPrecision(3)))} of ${N}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildNoisy} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildFiltered} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildCoefficients} />
        <ResponsiveChart
          className="min-w-0"
          aspect={ASPECT}
          build={buildGain}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={cutoff}
              onChange={(x) => set({ cutoff: snapCutoff(x) })}
              min={0.05}
              max={7.5}
              step={0.05}
              label="$\lambda_c$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
