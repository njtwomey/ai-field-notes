import { useMemo } from 'react'
import { FigureFrame, NumberField, Select, useParams, useTokens } from 'omai-render/react'
import { ImagePanel, Panel, type Outline } from '../_shared/ImagePanel'
import { METHOD_LABELS, ZONE_N, downsample, zonePlate, type Method } from '../_shared/preprocess'

const METHODS: { value: Method; label: string }[] = (Object.keys(METHOD_LABELS) as Method[]).map((m) => ({
  value: m,
  label: METHOD_LABELS[m],
}))

const SHORT: Record<Method, string> = {
  nearest: 'nearest',
  bilinear: 'bilinear',
  gaussian: 'Gaussian',
  area: 'area',
}

const percent = (v: number) => `${Math.round(100 * v)}%`

/** A dashed circle of radius r about (cx, cy), in image pixel coordinates. */
function ring(name: string, cx: number, cy: number, r: number, colour: string): Outline {
  const angles = Array.from({ length: 97 }, (_, i) => (2 * Math.PI * i) / 96)
  return {
    name,
    x: angles.map((a) => cx + r * Math.cos(a)),
    y: angles.map((a) => cy + r * Math.sin(a)),
    colour,
    width: 1.5,
    dashed: true,
  }
}

/** A zone plate shrunk by an integer factor k with two resampling methods side by side. */
export function DownsamplingAliasing() {
  const t = useTokens()
  const { values, set } = useParams({ k: 4, a: 'nearest' as Method, b: 'gaussian' as Method })
  const { k, a, b } = values
  const source = zonePlate()
  const d = useMemo(() => downsample(k, a, b), [k, a, b])

  // The ring where the source's local frequency reaches the output's Nyquist limit, in source and output pixels.
  const centre = (ZONE_N - 1) / 2
  const sourceRing = [ring('Nyquist ring', centre + 0.5, centre + 0.5, d.ring, t.tab1)]
  const outCentre = (centre - d.offset + 0.5) / k
  const outputRing = [ring('Nyquist ring', outCentre, outCentre, d.ring / k, t.tab1)]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Shrinking fine detail: aliasing and the anti-aliasing filter"
      caption={`A ${ZONE_N} × ${ZONE_N} zone plate, whose rings get finer with distance from the centre, shrunk by a factor $k$ with two resampling methods. Inside the dashed ring the rings are coarse enough for the smaller grid, and an ideal result keeps them; outside it they are finer than the output can hold, and an ideal result is flat grey. Moiré is the RMS contrast left outside the ring and detail kept is the RMS contrast inside it, both as a share of the source's contrast. Choose $k$ and the method in each panel. At the opening $k = 4$, nearest-neighbour sampling keeps 98% of the detail but fills the outside with phantom zone plates (99% moiré), while a Gaussian blur ($\\sigma = (k - 1)/2$ source pixels, scikit-image's default) before bilinear sampling cuts the moiré to 12% and keeps 71% of the detail; area averaging leaves 22% moiré, and bilinear interpolation without a filter leaves 62%.`}
      controls={
        <>
          <NumberField
            label="shrink factor $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={8}
            integer
            ladder={[2, 3, 4, 6, 8]}
          />
          <Select label="middle panel" value={a} options={METHODS} onChange={(v) => set({ a: v as Method })} />
          <Select label="right panel" value={b} options={METHODS} onChange={(v) => set({ b: v as Method })} />
        </>
      }
      readouts={[
        { label: 'output', value: `${d.n} × ${d.n} px` },
        { label: `moiré, ${SHORT[a]}`, value: percent(d.a.moire) },
        { label: `detail kept, ${SHORT[a]}`, value: percent(d.a.kept) },
        { label: `moiré, ${SHORT[b]}`, value: percent(d.b.moire) },
        { label: `detail kept, ${SHORT[b]}`, value: percent(d.b.kept) },
      ]}
    >
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <Panel title={`Source, ${ZONE_N} × ${ZONE_N}`}>
          <ImagePanel
            picture={source}
            outlines={sourceRing}
            label="Zone plate with the ring beyond which its rings are too fine for the output"
          />
        </Panel>
        <Panel title={`${METHOD_LABELS[a]}, ${d.n} × ${d.n}`}>
          <ImagePanel picture={d.a.image} outlines={outputRing} label={`Zone plate shrunk by ${METHOD_LABELS[a]}`} />
        </Panel>
        <Panel title={`${METHOD_LABELS[b]}, ${d.n} × ${d.n}`}>
          <ImagePanel picture={d.b.image} outlines={outputRing} label={`Zone plate shrunk by ${METHOD_LABELS[b]}`} />
        </Panel>
      </div>
    </FigureFrame>
  )
}
