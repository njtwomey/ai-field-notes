import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { FAMILIES, inverseLink, irls, simulate, type FamilyName, type LinkName } from './glm'

const N = 100
const GRID = Array.from(toFlat(linspace(-2, 2, 81)))

const LINK_LABELS: Partial<Record<LinkName, string>> = {
  identity: 'identity',
  log: 'log',
  logit: 'logit',
  probit: 'probit',
  cloglog: 'comp. log-log',
  inverse: 'inverse',
  sqrt: 'square root',
}
const FAMILY_NAMES = Object.keys(FAMILIES) as FamilyName[]
const FAMILY_OPTIONS = FAMILY_NAMES.map((f) => ({ value: f, label: FAMILIES[f].label }))
/** Each family's links, opening on the canonical one. */
const linkOptions = (f: FamilyName) =>
  FAMILIES[f].links.map((l) => ({
    value: l,
    label: l === FAMILIES[f].canonical ? `${LINK_LABELS[l] ?? l} (canonical)` : (LINK_LABELS[l] ?? l),
  }))
const CANONICAL = Object.fromEntries(FAMILY_NAMES.map((f) => [f, FAMILIES[f].canonical])) as Record<
  FamilyName,
  LinkName
>

export function GlmExplorer({ initialFamily = 'poisson' }: { initialFamily?: FamilyName }) {
  const { values, set } = useParams({ family: initialFamily, showPath: true as boolean, seed: 1 })
  const [links, setLinks] = useState<Record<FamilyName, LinkName>>(CANONICAL)
  const tk = useTokens()
  const familyName = values.family
  const linkName = links[familyName]
  const { seed, showPath } = values

  const data = useMemo(() => simulate(familyName, N, seed * 101 + familyName.length), [familyName, seed])
  const fit = useMemo(() => irls(data.x, data.y, familyName, linkName), [data, familyName, linkName])
  const last = fit.iterates.length - 1
  // The walk through the iterates restarts at iterate 0 for a new fit.
  const playback = usePlayback(last + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [fit, pause, seek])
  const k = Math.min(playback.frame, last)
  const inv = useMemo(() => inverseLink(linkName), [linkName])

  const yRange = useMemo((): [number, number] => {
    const yMax = Math.max(...data.y)
    return familyName === 'binomial' ? [-0.05, 1.05] : [Math.min(0, Math.min(...data.y)), Math.ceil(yMax * 1.05)]
  }, [data, familyName])

  const build = useCallback(
    (fig: Figure) => {
      const clip = (v: number) => Math.min(Math.max(v, yRange[0]), yRange[1])
      const curve = (b: [number, number]) => GRID.map((g) => clip(inv(b[0] + b[1] * g)))
      // Earlier iterates as one thin muted polyline broken by NaN, so they add no legend entry.
      const earlier = showPath ? fit.iterates.slice(0, k).map((it) => curve(it.beta)) : []
      return cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: tk.tab0 }]),
          lines([
            { name: 'true mean', x: GRID, y: GRID.map(data.truth), colour: tk.tab2, dash: 'dashed' },
            { name: `fitted mean, iterate ${k}`, x: GRID, y: curve(fit.iterates[k].beta), colour: tk.tab1 },
            ...(earlier.length
              ? [
                  {
                    x: earlier.flatMap((_, i) => (i === 0 ? GRID : [NaN, ...GRID])),
                    y: earlier.flatMap((c, i) => (i === 0 ? c : [NaN, ...c])),
                    colour: tk.muted,
                    width: 1,
                  },
                ]
              : []),
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-2, 2] }, y: { label: 'y', limits: yRange } },
      )
    },
    [data, fit, k, inv, showPath, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A GLM fitted by IRLS"
      playback={playback}
      caption={
        <>
          One hundred points drawn from the chosen family, with the true mean dashed. Each IRLS iterate solves a
          weighted least-squares problem on the working response. Step through the iterates: iterate 0 is the constant
          fit at the sample mean. The canonical link reaches the maximum in a handful of steps; the Gaussian family with
          the identity link needs one. A non-canonical link fits a different mean curve to the same data.
        </>
      }
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="family" value={familyName} options={FAMILY_OPTIONS} onChange={(v) => set({ family: v })} />
            <Select
              key={familyName}
              label="link"
              value={linkName}
              options={linkOptions(familyName)}
              onChange={(v) => setLinks((ls) => ({ ...ls, [familyName]: v }))}
            />
            <Toggle label="show earlier iterates" value={showPath} onChange={(v) => set({ showPath: v })} />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
          </div>
          <Player controller={playback} stamp={(v) => `iterate ${v}`} />
        </div>
      }
      readouts={[
        { label: 'β₀', value: formatNumber(fit.iterates[k].beta[0]) },
        { label: 'β₁', value: formatNumber(fit.iterates[k].beta[1]) },
        { label: 'deviance', value: formatNumber(fit.iterates[k].deviance) },
        { label: 'iterations to converge', value: fit.converged ? String(last) : `> ${last}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
