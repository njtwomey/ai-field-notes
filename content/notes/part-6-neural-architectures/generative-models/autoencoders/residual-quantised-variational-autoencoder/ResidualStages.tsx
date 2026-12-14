import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { namedCloud } from '../_shared/data'
import { codePrefixTree, residualQuantiser, rqDecode, rqEncode } from '../_shared/residual-quantiser'

const N = 400
const SPAN = 3
const PANEL = 300

type DataKind = 'gaussian' | 'pinwheel' | 'moons'
const DATA_OPTIONS: { value: DataKind; label: string }[] = [
  { value: 'gaussian', label: 'standard normal' },
  { value: 'pinwheel', label: 'pinwheel (4 arms)' },
  { value: 'moons', label: 'two moons' },
]
const SIZES: { value: number; label: string }[] = [2, 3, 4, 8].map((k) => ({ value: k, label: String(k) }))

/**
 * Residual quantisation of fixed 2-d points, with no network: one k-means codebook per stage, each trained on the
 * residuals the stages before it leave. The reconstruction after d stages is the sum of the first d chosen codewords.
 */
export function ResidualStages() {
  const tokens = useTokens()
  const { values, set } = useParams({ data: 'pinwheel' as DataKind, codewords: 4, levels: 3, seed: 1 })
  const { data, codewords, levels, seed } = values

  const x = useMemo(() => namedCloud(data, N, `rq-vae/stages/${data}`), [data])
  const f = useMemo(() => {
    const rq = residualQuantiser(x, { levels, codewords, key: keyFromPath(0, 'rq-vae/stages/fit', seed) })
    const codes = rqEncode(rq, x)
    const byStage = Array.from({ length: levels }, (_, d) => rqDecode(rq, codes, d + 1))
    const tree = codePrefixTree(codes, levels)
    return {
      first: Array.from({ length: N }, (_, i) => codes[i * levels] ?? 0),
      byStage,
      prefixes: Array.from({ length: levels }, (_, d) => tree.filter((n) => n.depth === d + 1).length),
      distortion: [...rq.distortionByLevel],
    }
  }, [x, levels, codewords, seed])

  // One walk-through over the stages, back at stage 1 for every new fit.
  const playback = usePlayback(levels, { fps: 2 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [f, pause, seek])
  const stage = Math.min(playback.frame, levels - 1)

  const raw = useMemo(() => ({ x: x.map((p) => p[0] ?? 0), y: x.map((p) => p[1] ?? 0) }), [x])
  // The reconstructions after the stage played, one series per stage-1 codeword, so a cluster keeps its colour as it
  // splits at later stages.
  const groups = useMemo(
    () =>
      Array.from({ length: codewords }, (_, k) => {
        const rows = (f.byStage[stage] ?? []).filter((_, i) => f.first[i] === k)
        return { x: rows.map((p) => p[0] ?? 0), y: rows.map((p) => p[1] ?? 0) }
      }),
    [f, stage, codewords],
  )
  const levelsAxis = useMemo(() => Array.from({ length: levels }, (_, d) => d + 1), [levels])
  const slots = useMemo(
    () => [tokens.tab0, tokens.tab1, tokens.tab2, tokens.tab3, tokens.tab4, tokens.tab5, tokens.tab6, tokens.tab7],
    [tokens],
  )

  const buildPoints = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', ...raw, colour: tokens.muted, size: 3, opacity: 0.7 }]),
          points(
            groups.map((g, k) => ({
              name: `stage-1 codeword ${k + 1}`,
              ...g,
              colour: slots[k % slots.length] ?? tokens.fg,
              size: 6,
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-SPAN, SPAN] },
          y: { label: '$x_2$', limits: [-SPAN, SPAN] },
        },
      ),
    [raw, groups, slots, tokens],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'error after $d$ stages', x: levelsAxis, y: f.distortion, colour: tokens.fg }]),
          points([
            { name: 'stage played', x: [stage + 1], y: [f.distortion[stage] ?? NaN], colour: tokens.fg, size: 9 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'stages used d', limits: [0.5, levels + 0.5] },
          y: { label: 'mean squared error after d stages', scale: 'log' },
        },
      ),
    [levelsAxis, f, stage, levels, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Residual quantisation, stage by stage"
      playback={playback}
      caption={`Residual quantisation of ${N} fixed points (grey), with no network. Stage 1 runs $k$-means with $K$ codewords on the points; stage $d$ runs $k$-means on the residuals the first $d - 1$ stages leave. The reconstruction after $d$ stages is the sum of the first $d$ chosen codewords (coloured dots, one colour per stage-1 codeword). Play the stages: after stage 1 the points snap to at most $K$ places, after stage 2 to at most $K^2$, and each cluster splits inside its stage-1 colour, because later stages only add corrections. Right: the mean squared error after each stage (ink), on a log scale, which never rises; the dot marks the stage played. The readouts count the distinct code prefixes after the stage played, out of at most $K^d$.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={4} collapsible={false}>
            <Select label="data" value={data} options={DATA_OPTIONS} onChange={(v) => set({ data: v })} />
            <Select
              label="codewords per stage $K$"
              value={codewords}
              options={SIZES}
              onChange={(v) => set({ codewords: v })}
            />
            <NumberField
              label="stages $D$"
              value={levels}
              onChange={(v) => set({ levels: v })}
              min={1}
              max={5}
              integer
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          </ControlPanel>
          <Player controller={playback} stamp={(s) => `stage ${s + 1} of ${levels}`} />
        </div>
      }
      readouts={[
        { label: 'distinct prefixes', value: `${f.prefixes[stage] ?? 0} of ≤ ${codewords ** (stage + 1)}` },
        { label: `mean squared error after stage ${stage + 1}`, value: formatNumber(f.distortion[stage] ?? NaN) },
        { label: 'bits per point', value: formatNumber((stage + 1) * Math.log2(codewords)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart className="min-w-0" aspect={430 / PANEL} narrowAspect={350 / PANEL} build={buildPoints} />
        <ResponsiveChart className="min-w-0" aspect={290 / PANEL} narrowAspect={350 / PANEL} build={buildError} />
      </div>
    </FigureFrame>
  )
}
