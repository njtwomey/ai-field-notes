import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { svd } from 'omai-engine/numerics/linalg'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { testImage } from './testImage'

/** The 64 × 64 test image and its thin SVD from the engine: U (columns), the singular values s, and Vᵀ (rows). */
function imageSvd() {
  const image = testImage(64)
  const { u, s, vh } = svd(image)
  return { image, u: toArray(u) as number[][], s: toFlat(s), vh: toArray(vh) as number[][] }
}

/** An image panel: intensities on equal axes, one cell per pixel. */
const imagePanel = (fig: Figure, z: number[][], size: number) =>
  cartesian(
    [
      heatmap(z, {
        x: [0, size - 1],
        y: [0, size - 1],
        smooth: 'cells',
        ramp: palette.sequential,
        range: [0, 1],
        colourBar: false,
        label: 'intensity',
      }),
    ],
    {
      figure: fig,
      aspect: 'equal',
      x: { limits: [-0.5, size - 0.5] },
      y: { limits: [-0.5, size - 0.5] },
    },
  )

/** Rank-k reconstructions of a test image from its SVD. */
export function LowRankImage() {
  const tk = useTokens()
  const data = useMemo(imageSvd, [])
  // The test image is 64 × 64, so its rank is at most 64.
  const { values: state, set } = useParams({ k: 4 })
  const size = data.s.length
  const k = Math.min(state.k, size)
  const r = useMemo(() => {
    // A_k = Σ_{i<k} σᵢ uᵢ vᵢᵀ; rows are reversed so the first image row is drawn at the top.
    const approx = Array.from({ length: size }, (_, row) =>
      Array.from({ length: size }, (_, col) => {
        let v = 0
        for (let i = 0; i < k; i++) v += data.s[i] * data.u[row][i] * data.vh[i][col]
        return v
      }),
    ).reverse()
    const total = data.s.reduce((acc, s) => acc + s * s, 0)
    const kept = data.s.slice(0, k).reduce((acc, s) => acc + s * s, 0)
    const axis = Array.from({ length: size }, (_, i) => i)
    // A log axis cannot show the exact zeros of a rank-deficient image, so the spectrum stops at the last nonzero value.
    const rank = data.s.filter((v) => v > 1e-9).length
    const index = axis.slice(0, rank).map((i) => i + 1)
    const sv = data.s.slice(0, rank)
    const spectrum = {
      kept: { x: index.slice(0, k), y: sv.slice(0, k) },
      discarded: { x: index.slice(k), y: sv.slice(k) },
      all: { x: index, y: sv },
    }
    return {
      size,
      axis,
      approx,
      original: [...data.image].reverse(),
      energy: kept / total,
      error: Math.sqrt((total - kept) / total),
      storage: (k * (2 * size + 1)) / (size * size),
      rank,
      spectrum,
    }
  }, [data, k, size])

  const buildOriginal = useCallback((fig: Figure) => imagePanel(fig, r.original, r.size), [r])
  const buildApprox = useCallback((fig: Figure) => imagePanel(fig, r.approx, r.size), [r])
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '__spectrum', ...r.spectrum.all, colour: tk.muted, width: 1 }]),
          points([
            { name: 'kept', ...r.spectrum.kept, colour: tk.tab0, size: 6 },
            // An empty point set has nothing to draw, so the discarded set is left out at full rank.
            ...(r.spectrum.discarded.x.length > 0
              ? [{ name: 'discarded', ...r.spectrum.discarded, colour: tk.muted, size: 5 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'i', limits: [0, r.size + 1] },
          y: { label: 'σᵢ', scale: 'log', limits: [0.01, 100] },
        },
      ),
    [r, tk],
  )

  // The cut sits between bar k (kept) and bar k + 1 (discarded); dragging it picks the nearest such gap.
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Keeping the k largest singular values"
      caption={`The rank-$k$ approximation keeps the first $k$ terms $\\sigma_i u_i v_i^\\top$. The smooth gradient, the disc and the bar appear within a few terms; the diagonal band and the checkerboard need many, because they are not aligned with rows and columns. No other rank-$k$ matrix is closer to the image. Below: the singular values on a log scale, the kept ones in blue. The image has rank ${r.rank}, so its last ${r.size - r.rank} singular values are exactly zero and are not drawn. Drag the dashed cut on the spectrum to choose $k$.`}
      controls={
        <NumberField
          label="rank k"
          value={state.k}
          onChange={(v) => set({ k: v })}
          min={1}
          max={64}
          integer
          ladder={[1, 4, 16, 64]}
        />
      }
      readouts={[
        { label: 'energy kept Σσᵢ² (i ≤ k) / Σσᵢ²', value: `${(100 * r.energy).toFixed(1)}%` },
        { label: 'relative Frobenius error', value: `${(100 * r.error).toFixed(1)}%` },
        { label: 'numbers stored vs full image', value: `${(100 * r.storage).toFixed(0)}%` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="mx-auto w-full max-w-xs">
          <p className="mb-1 text-center text-sm font-medium">Original</p>
          <ResponsiveChart square build={buildOriginal} />
        </div>
        <div className="mx-auto w-full max-w-xs">
          <p className="mb-1 text-center text-sm font-medium">Rank {k}</p>
          <ResponsiveChart square build={buildApprox} />
        </div>
        <div className="md:col-span-2">
          <p className="mb-1 text-center text-sm font-medium">Singular values</p>
          <ResponsiveChart
            aspect={3.2}
            narrowAspect={1.8}
            build={buildSpectrum}
            overlay={
              <DraggableLine
                colour={tk.tab1}
                axis="x"
                value={k + 0.5}
                onChange={(x) => set({ k: Math.min(Math.max(Math.round(x - 0.5), 1), r.size) })}
                min={1.5}
                max={r.size + 0.5}
                step={1}
                keyStep={1}
                label="k"
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
