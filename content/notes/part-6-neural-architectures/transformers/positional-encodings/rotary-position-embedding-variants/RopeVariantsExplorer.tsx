import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { band, cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ControlPanel, FigureFrame, NumberField, ResponsiveChart, useTokens, Select } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'

/** Thin and muted curve styles. */
const thin = { width: 1, opacity: 0.45 }
const mutedOf = (t: Tokens) => ({ colour: t.muted, width: 1, opacity: 0.7 })

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

type View = 'xpos' | '2d'
type Scheme2d = 'axial' | 'mixed'
const VIEW_OPTIONS: { value: View; label: string }[] = [
  { value: 'xpos', label: '1D: xPos exponential decay vs standard RoPE' },
  { value: '2d', label: '2D: Axial vs Mixed RoPE spatial kernels' },
]

const SCHEME_OPTIONS: { value: Scheme2d; label: string }[] = [
  { value: 'axial', label: 'Axial 2D RoPE (separable x and y channels)' },
  { value: 'mixed', label: 'Mixed 2D RoPE (directional orientation vectors)' },
]

export function RopeVariantsExplorer() {
  const tk = useTokens()
  const [view, setView] = useState<View>('xpos')

  // xPos parameters
  const [base, setBase] = useState(10000)
  const [gamma, setGamma] = useState(0.4)
  const [headDim, setHeadDim] = useState(64)
  const [pairIdx, setPairIdx] = useState(0)
  const [maxDist, setMaxDist] = useState(512)

  // 2D RoPE parameters
  const [scheme2d, setScheme2d] = useState<Scheme2d>('axial')
  const [gridSize, setGridSize] = useState(15) // grid from -gridSize to +gridSize
  const [base2d, setBase2d] = useState(100)

  // ── 1. xPos computations ───────────────────────────────────────────────────
  const numPairs = Math.floor(headDim / 2)
  const safePairIdx = Math.min(pairIdx, numPairs - 1)

  const freqs = useMemo(
    () => Float64Array.from({ length: numPairs }, (_, i) => base ** ((-2 * i) / headDim)),
    [base, headDim, numPairs],
  )

  const zetas = useMemo(
    () => Float64Array.from({ length: numPairs }, (_, i) => (i / numPairs + gamma) / (1 + gamma)),
    [numPairs, gamma],
  )

  const thetaFocal = freqs[safePairIdx]
  const zetaFocal = zetas[safePairIdx]

  const xposCurves = useMemo(() => {
    const steps = 300
    const xs = Float64Array.from({ length: steps }, (_, s) => (s * maxDist) / (steps - 1))

    // Focal pair single channel
    const ropeSingle = Float64Array.from(xs, (d) => Math.cos(d * thetaFocal))
    const xposSingle = Float64Array.from(xs, (d) => zetaFocal ** d * Math.cos(d * thetaFocal))
    const envUpper = Float64Array.from(xs, (d) => zetaFocal ** d)
    const envLower = Float64Array.from(xs, (d) => -(zetaFocal ** d))

    // Aggregate expected kernel across all pairs: sum cos(d * theta_i) / numPairs
    const ropeAgg = Float64Array.from(xs, (d) => {
      let sum = 0
      for (let i = 0; i < numPairs; i++) sum += Math.cos(d * freqs[i])
      return sum / numPairs
    })

    const xposAgg = Float64Array.from(xs, (d) => {
      let sum = 0
      for (let i = 0; i < numPairs; i++) sum += zetas[i] ** d * Math.cos(d * freqs[i])
      return sum / numPairs
    })

    return { xs, ropeSingle, xposSingle, envUpper, envLower, ropeAgg, xposAgg }
  }, [maxDist, thetaFocal, zetaFocal, freqs, zetas, numPairs])

  // ── 2. 2D RoPE computations ─────────────────────────────────────────────────
  const numPairs2D = 32
  const freqs2D = useMemo(
    () =>
      Float64Array.from({ length: numPairs2D }, (_, i) => base2d ** ((-2 * (i % (numPairs2D / 2))) / (numPairs2D / 2))),
    [base2d, numPairs2D],
  )

  const angles2D = useMemo(
    () => Float64Array.from({ length: numPairs2D }, (_, i) => (Math.PI * i) / numPairs2D),
    [numPairs2D],
  )

  const gridCoords = useMemo(() => {
    const coords: number[] = []
    for (let g = -gridSize; g <= gridSize; g++) coords.push(g)
    return coords
  }, [gridSize])

  const rasterData = useMemo(() => {
    const z: number[][] = []
    const half = Math.floor(numPairs2D / 2)

    for (const dy of gridCoords) {
      const row: number[] = []
      for (const dx of gridCoords) {
        let score = 0
        if (scheme2d === 'axial') {
          // Half dimensions rotate by dx, half by dy
          for (let i = 0; i < half; i++) {
            score += Math.cos(dx * freqs2D[i])
            score += Math.cos(dy * freqs2D[i])
          }
        } else {
          // Mixed: each pair has direction vector (cos alpha_i, sin alpha_i)
          for (let i = 0; i < numPairs2D; i++) {
            const thX = freqs2D[i] * Math.cos(angles2D[i])
            const thY = freqs2D[i] * Math.sin(angles2D[i])
            score += Math.cos(dx * thX + dy * thY)
          }
        }
        row.push(score / numPairs2D)
      }
      z.push(row)
    }
    return z
  }, [gridCoords, scheme2d, numPairs2D, freqs2D, angles2D])

  // 1D cross-sections: on-axis vs diagonal
  const crossSections = useMemo(() => {
    const rs = Float64Array.from({ length: gridSize + 1 }, (_, r) => r)
    const half = Math.floor(numPairs2D / 2)

    const onAxis = Float64Array.from(rs, (r) => {
      let score = 0
      if (scheme2d === 'axial') {
        for (let i = 0; i < half; i++) score += Math.cos(r * freqs2D[i]) + 1
      } else {
        for (let i = 0; i < numPairs2D; i++) {
          const thX = freqs2D[i] * Math.cos(angles2D[i])
          score += Math.cos(r * thX)
        }
      }
      return score / numPairs2D
    })

    const diagonal = Float64Array.from(rs, (r) => {
      const coord = r / Math.SQRT2
      let score = 0
      if (scheme2d === 'axial') {
        for (let i = 0; i < half; i++) score += 2 * Math.cos(coord * freqs2D[i])
      } else {
        for (let i = 0; i < numPairs2D; i++) {
          const thX = freqs2D[i] * Math.cos(angles2D[i])
          const thY = freqs2D[i] * Math.sin(angles2D[i])
          score += Math.cos(coord * (thX + thY))
        }
      }
      return score / numPairs2D
    })

    return { rs, onAxis, diagonal }
  }, [gridSize, scheme2d, numPairs2D, freqs2D, angles2D])

  // Charts: coloured curves take palette slots in order; muted and emphasis curves take none.
  const pairChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'xPos decay envelope',
              x: xposCurves.xs,
              lower: xposCurves.envLower,
              upper: xposCurves.envUpper,
              colour: tk.tab0,
              opacity: 0.1,
            },
          ]),
          lines([
            { name: 'RoPE $\\cos(d\\,\\theta_i)$', x: xposCurves.xs, y: xposCurves.ropeSingle, ...mutedOf(tk) },
            {
              name: 'xPos $\\zeta^d \\cos(d\\,\\theta_i)$',
              x: xposCurves.xs,
              y: xposCurves.xposSingle,
              colour: tk.fg,
              width: 2,
            },
            {
              name: '$+\\zeta^d$ upper bound',
              x: xposCurves.xs,
              y: xposCurves.envUpper,
              colour: tk.tab1,
              dash: 'dashed',
              ...thin,
            },
            {
              name: '$-\\zeta^d$ lower bound',
              x: xposCurves.xs,
              y: xposCurves.envLower,
              colour: tk.tab2,
              dash: 'dashed',
              ...thin,
            },
          ]),
        ],
        {
          figure: fig,
          title: `pair #${safePairIdx}: rotation & decay envelope`,
          x: { label: 'relative token distance $d = |m - n|$', limits: [0, maxDist] },
          y: { label: 'pair contribution', limits: [-1.05, 1.05] },
        },
      ),
    [xposCurves, safePairIdx, maxDist, tk],
  )
  const kernelChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'zero level', x: [0, maxDist], y: [0, 0], dash: 'dashed', ...mutedOf(tk), width: 1, opacity: 0.45 },
            { name: 'RoPE mean kernel', x: xposCurves.xs, y: xposCurves.ropeAgg, ...mutedOf(tk) },
            { name: 'xPos mean kernel', x: xposCurves.xs, y: xposCurves.xposAgg, colour: tk.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: 'aggregate attention kernel $K(d)$ over all pairs',
          x: { label: 'relative token distance $d = |m - n|$', limits: [0, maxDist] },
          y: { label: 'mean dot-product kernel $K(d)$', limits: [-0.3, 1.05] },
        },
      ),
    [xposCurves, maxDist, tk],
  )
  const spatialChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(rasterData, {
            x: gridCoords,
            y: gridCoords,
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
            range: [-0.4, 1.0],
            centre: 0,
            label: 'kernel $K(\\Delta x, \\Delta y)$',
          }),
        ],
        {
          figure: fig,
          title: `${scheme2d === 'axial' ? 'Axial' : 'Mixed'} 2D spatial attention kernel`,
          x: { label: 'horizontal displacement $\\Delta x$ (patches)', limits: [-gridSize, gridSize] },
          y: { label: 'vertical displacement $\\Delta y$ (patches)', limits: [-gridSize, gridSize] },
        },
      ),
    [rasterData, gridCoords, scheme2d, gridSize, tk],
  )
  const sectionChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'zero response',
              x: [0, gridSize],
              y: [0, 0],
              dash: 'dashed',
              ...mutedOf(tk),
              width: 1,
              opacity: 0.45,
            },
            {
              name: 'on-axis response ($\\Delta y = 0$)',
              x: crossSections.rs,
              y: crossSections.onAxis,
              colour: tk.fg,
              width: 2,
            },
            {
              name: 'diagonal response ($\\Delta x = \\Delta y$)',
              x: crossSections.rs,
              y: crossSections.diagonal,
              colour: tk.tab0,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'directional cross-sections: on-axis vs diagonal',
          x: { label: 'radial displacement $r$ (patches)', limits: [0, gridSize] },
          y: { label: 'kernel response $K(r)$', limits: [-0.4, 1.05] },
        },
      ),
    [crossSections, gridSize, tk],
  )

  const at5 = Math.min(5, gridSize)
  const readouts =
    view === 'xpos'
      ? [
          { label: `focal pair #${safePairIdx} (of ${numPairs}): frequency $\\theta_i$`, value: fmt(thetaFocal, 4) },
          { label: 'wavelength $\\lambda$', value: `${fmt((2 * Math.PI) / thetaFocal, 1)} tokens` },
          { label: 'xPos scale $\\zeta_i$', value: fmt(zetaFocal, 4) },
          { label: 'half-life (50% decay)', value: `${fmt(Math.log(0.5) / Math.log(zetaFocal), 1)} tokens` },
          {
            label: 'RoPE tail variance',
            value: safePairIdx < numPairs / 3 ? 'high (undamped ripples)' : 'low (slow drift)',
          },
          { label: `xPos envelope at $d$ = ${maxDist}`, value: fmt(zetaFocal ** maxDist, 5) },
        ]
      : [
          { label: 'scheme', value: scheme2d === 'axial' ? 'Axial (separable)' : 'Mixed (omnidirectional)' },
          { label: 'on-axis response at $r = 5$', value: fmt(crossSections.onAxis[at5]) },
          { label: 'diagonal response at $r = 5$', value: fmt(crossSections.diagonal[at5]) },
          {
            label: 'diagonal-to-axial ratio',
            value: `${fmt((100 * crossSections.diagonal[at5]) / Math.max(1e-4, crossSections.onAxis[at5]))}%`,
          },
        ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rotary position embedding variants: xPos and 2D spatial RoPE"
      purpose="Visualizes how rotary positional variants overcome standard RoPE limitations: xPos multiplies rotation by an exponential envelope to damp long-range oscillations and enable length extrapolation, while 2D Mixed RoPE eliminates the directional cross-artifacts of 2D Axial RoPE."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Explorer perspective" columns={2} collapsible={false}>
            <Select label="Variant family" value={view} onChange={setView} options={VIEW_OPTIONS} />
            {view === 'xpos' ? (
              <Select
                label="Head dimension"
                value={headDim}
                onChange={setHeadDim}
                options={[
                  { value: 32, label: '$d_{\\mathrm{head}} = 32$ (16 pairs)' },
                  { value: 64, label: '$d_{\\mathrm{head}} = 64$ (32 pairs)' },
                  { value: 128, label: '$d_{\\mathrm{head}} = 128$ (64 pairs)' },
                ]}
              />
            ) : (
              <Select label="2D RoPE formulation" value={scheme2d} onChange={setScheme2d} options={SCHEME_OPTIONS} />
            )}
          </ControlPanel>
          {view === 'xpos' ? (
            <ControlPanel title="xPos tuning" columns={4} collapsible={false}>
              <NumberField
                label="Focal pair index $i$"
                value={safePairIdx}
                onChange={setPairIdx}
                min={0}
                max={numPairs - 1}
                step={1}
                integer
              />
              <NumberField
                label="Decay constant $\gamma$"
                value={gamma}
                onChange={setGamma}
                min={0.1}
                max={1.5}
                step={0.05}
              />
              <NumberField
                label="Base frequency $b$"
                value={base}
                onChange={setBase}
                min={1000}
                max={50000}
                step={1000}
                integer
              />
              <NumberField
                label="Sequence horizon"
                value={maxDist}
                onChange={setMaxDist}
                min={128}
                max={1024}
                step={64}
                integer
              />
            </ControlPanel>
          ) : (
            <ControlPanel title="2D grid geometry" columns={2} collapsible={false}>
              <NumberField
                label="Patch radius"
                value={gridSize}
                onChange={setGridSize}
                min={8}
                max={25}
                step={1}
                integer
              />
              <NumberField
                label="2D frequency base"
                value={base2d}
                onChange={setBase2d}
                min={20}
                max={500}
                step={20}
                integer
              />
            </ControlPanel>
          )}
        </div>
      }
      readouts={readouts}
      caption={
        view === 'xpos'
          ? `xPos dampens high-frequency positional oscillations. Left: Pair #${safePairIdx} contribution. Standard RoPE (blue curve) oscillates endlessly with unit amplitude; xPos (red curve) is bound by the exponential envelope $\\pm\\zeta_i^d$ (shaded region), where high-frequency pairs decay in tens of tokens while slow pairs persist over hundreds. Right: Expected dot-product kernel averaged over all ${numPairs} pairs. RoPE retains volatile pseudo-random fluctuations at large token separations, causing out-of-distribution attention collapse; xPos smoothly decays to 0, providing length extrapolation.`
          : `2D RoPE comparison for vision and multimodal tokens. Left: 2D spatial attention response $K(\\Delta x, \\Delta y)$. Axial RoPE creates pronounced horizontal and vertical cross-artifacts because $x$ and $y$ coordinates rotate independent coordinate halves, penalizing diagonal neighbours. Mixed RoPE rotates channels along diverse radial vectors, yielding an isotropic receptive field. Right: Cross-section response comparing on-axis displacement ($\\Delta x = r$, $\\Delta y = 0$) against diagonal displacement ($\\Delta x = \\Delta y = r/\\sqrt{2}$).`
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        {view === 'xpos' ? (
          <>
            <ResponsiveChart className="min-w-0" aspect={1.25} build={pairChart} />
            <ResponsiveChart className="min-w-0" aspect={1.25} build={kernelChart} />
          </>
        ) : (
          <>
            <ResponsiveChart className="min-w-0" aspect={1.25} build={spatialChart} />
            <ResponsiveChart className="min-w-0" aspect={1.25} build={sectionChart} />
          </>
        )}
      </div>
    </FigureFrame>
  )
}
