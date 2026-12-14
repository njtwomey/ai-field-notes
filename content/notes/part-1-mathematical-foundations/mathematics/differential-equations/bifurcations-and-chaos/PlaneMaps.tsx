import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import palette from '@design/palette.json'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { PlaneMapKind, PlaneMapsInput, PlaneMapsResult } from './plane-maps.stage'

const fmt = (v: number) => formatNumber(v)

type PlaneMap = {
  label: string
  param: { label: string; min: number; max: number; initial: number }
  xr: [number, number]
  yr: [number, number]
  /** Raster rows (the x axis always has 220 columns). */
  ny: number
  /** Iterates dropped from each raster orbit. */
  discard: number
  starts: number[][]
}

const TAU = 2 * Math.PI
const REVEAL = 1000

const PLANE_MAPS = {
  henon: {
    label: 'Hénon map',
    param: { label: 'a (with b = 0.3)', min: 1, max: 1.42, initial: 1.4 },
    xr: [-1.5, 1.5],
    yr: [-0.45, 0.45],
    ny: 120,
    discard: 100,
    starts: [[0.1, 0.1]],
  },
  standard: {
    label: 'Chirikov standard map',
    param: { label: 'stochasticity parameter K', min: 0, max: 2.5, initial: 0.97 },
    xr: [0, TAU],
    yr: [0, TAU],
    ny: 220,
    discard: 0,
    starts: Array.from({ length: 40 }, (_, k) => [Math.PI + 0.01 * k, (TAU * (k + 0.5)) / 40]),
  },
} satisfies Record<PlaneMapKind, PlaneMap>
type PlaneName = keyof typeof PLANE_MAPS

/** The last finished result, kept while a new one computes. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function PlaneMaps() {
  const tk = useTokens()
  const { values, set } = useParams({ map: 'henon' as PlaneName, p: PLANE_MAPS.henon.param.initial })
  const which = values.map
  const pm: PlaneMap = PLANE_MAPS[which]
  const p = values.p

  // The orbits, raster and spectrum take about half a second on omai's tensor maps, so they run in the stage worker.
  const stages = useMemo(
    () => [
      contentStage<undefined, PlaneMapsResult>({
        name: 'iterating the map',
        module: 'bifurcations-and-chaos/plane-maps',
        fn: 'planeMaps',
        input: (): PlaneMapsInput => ({
          kind: which,
          p,
          xr: pm.xr,
          yr: pm.yr,
          nx: 220,
          ny: pm.ny,
          starts: pm.starts,
          total: 30_000,
          discard: pm.discard,
          reveal: REVEAL,
        }),
      }),
    ],
    [which, p, pm],
  )
  const job = useJob<PlaneMapsResult>({ stages, inputs: [which, p] })
  const held = useLastResult(job.phase === 'done' ? job.result : undefined)
  // A result of the other map is not drawn on this map's axes.
  const shown = held !== undefined && held.kind === which ? held : undefined
  const stale = shown === undefined || shown.p !== p
  const picture = shown?.picture
  const first = shown?.first ?? { x: [], y: [] }
  const spectrum = shown?.spectrum ?? []

  const player = usePlayback(REVEAL + 1, { fps: 30 })
  const k = Math.min(player.frame, Math.max(0, first.x.length - 1))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(picture
            ? [
                heatmap(picture.z, {
                  x: picture.x,
                  y: picture.y,
                  ramp: palette.sequential,
                  colourBar: false,
                  label: 'log(1 + visits)',
                  opacity: stale ? 0.3 : 0.6,
                }),
              ]
            : []),
          points([
            {
              name: 'first orbit so far',
              x: first.x.slice(0, k + 1),
              y: first.y.slice(0, k + 1),
              colour: tk.tab7,
              size: 3,
            },
            {
              name: 'current iterate',
              x: first.x.slice(k, k + 1),
              y: first.y.slice(k, k + 1),
              colour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: which === 'henon' ? 'x' : 'position θ', limits: pm.xr },
          y: { label: which === 'henon' ? 'y' : 'momentum p', limits: pm.yr },
        },
      ),
    [picture, first, k, stale, which, pm, tk],
  )

  return (
    <FigureFrame
      title="Chaotic maps of the plane: Hénon and standard map"
      purpose="Dissipative maps like the Hénon attractor contract phase space volume onto a fractal strange attractor. Area-preserving maps like the Chirikov standard map break invariant KAM tori into a chaotic sea."
      width="fill"
      height="auto"
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              label="map"
              value={which}
              options={(Object.keys(PLANE_MAPS) as PlaneName[]).map((key) => ({
                value: key,
                label: PLANE_MAPS[key].label,
              }))}
              onChange={(key) => set({ map: key, p: PLANE_MAPS[key].param.initial })}
            />
            <NumberField
              label={pm.param.label}
              value={p}
              onChange={(v) => set({ p: v })}
              min={pm.param.min}
              max={pm.param.max}
              step={0.01}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">Orbit animation</span>
            <Player controller={player} stamp={(i) => `iteration n = ${i}`} />
          </div>
        </div>
      }
      readouts={[
        {
          label: 'Lyapunov spectrum (λ₁, λ₂)',
          value:
            job.phase === 'error'
              ? `failed: ${String(job.error)}`
              : spectrum.length === 2 && !stale
                ? spectrum.map(fmt).join(', ')
                : 'computing…',
        },
        {
          label: 'trace log|det J| (sum)',
          value: spectrum.length === 2 && !stale ? fmt((spectrum[0] ?? 0) + (spectrum[1] ?? 0)) : '—',
        },
        {
          label: 'dissipative vs Hamiltonian',
          value: which === 'henon' ? 'dissipative (det J = −b)' : 'symplectic (det J = 1)',
        },
      ]}
      caption="30,000 iterates in phase space (one orbit for Hénon; 40 orbits started along $\theta = \pi$ for the standard map). Press play to draw the first orbit (red) one iterate at a time. The Hénon orbit collapses onto the Cantor-like strange attractor; the standard map transitions from smooth invariant KAM curves to chaotic diffusion as $K$ increases."
      playback={player}
    >
      <ResponsiveChart aspect={1.6} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
