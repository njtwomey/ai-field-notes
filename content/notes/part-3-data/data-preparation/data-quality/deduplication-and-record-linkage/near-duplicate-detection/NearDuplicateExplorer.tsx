import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { keyFromPath } from 'omai-engine/random'
import {
  hammingDistance64,
  jaccard,
  minhash,
  minhashJaccard,
  minhashPermutations,
  shingles,
  simhash,
} from 'omai-engine/text'
import { Textarea } from '@/components/ui/textarea'

const PRESETS = {
  reworded: {
    label: 'reworded paragraph',
    a: 'Large language models require rigorous deduplication to prevent verbatim memorisation and train-test contamination.',
    b: 'Rigorous deduplication is required for large language models to avoid verbatim memorisation and test set contamination.',
  },
  typo: {
    label: 'minor edit / typo',
    a: 'The quick brown fox jumps over the lazy sleeping canine in the park.',
    b: 'The quick brown fox jumped over the lazy sleeping canine in the park.',
  },
  boilerplate: {
    label: 'shared boilerplate',
    a: 'Copyright 2026 Acme Corp. All rights reserved. Terms and conditions apply. User login page.',
    b: 'Copyright 2026 Acme Corp. All rights reserved. Terms and conditions apply. Contact support page.',
  },
  distinct: {
    label: 'distinct topics',
    a: 'Gradient descent computes the Jacobian matrix of partial derivatives to update network weights iteratively.',
    b: 'Convolutional filters preserve translation equivariance across multi-channel image representations.',
  },
} as const

type PresetKey = keyof typeof PRESETS | 'custom'

const MAX_HASHES = 128

function tokenize(text: string): string[] {
  const clean = text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .trim()
  return clean ? clean.split(/\s+/) : []
}

function getShingles(text: string, k: number, unit: 'word' | 'char'): Set<string> {
  const input = unit === 'word' ? tokenize(text) : text.toLowerCase().replace(/\s+/g, ' ').trim()
  return new Set(shingles(input, { size: k, unit }))
}

const PRESET_OPTIONS: { value: PresetKey; label: string }[] = [
  ...(Object.keys(PRESETS) as (keyof typeof PRESETS)[]).map((key) => ({
    value: key,
    label: PRESETS[key].label,
  })),
  { value: 'custom', label: 'custom' },
]

type Method = 'minhash' | 'simhash'

const METHOD_OPTIONS: { value: Method; label: string }[] = [
  { value: 'minhash', label: 'MinHash (shingle Jaccard)' },
  { value: 'simhash', label: 'SimHash (token cosine)' },
]

type Unit = 'word' | 'char'

const UNIT_OPTIONS: { value: Unit; label: string }[] = [
  { value: 'word', label: 'words' },
  { value: 'char', label: 'characters' },
]

export function NearDuplicateExplorer() {
  const { values, set } = useParams({
    preset: 'reworded' as PresetKey,
    method: 'minhash' as Method,
    unit: 'word' as Unit,
    k: 3,
    K: 64,
    threshold: 0.6,
    seed: 42,
    customA: PRESETS.reworded.a as string,
    customB: PRESETS.reworded.b as string,
  })

  const { a, b } = values.preset === 'custom' ? { a: values.customA, b: values.customB } : PRESETS[values.preset]
  // Editing either text switches to the custom example, starting from the texts on screen.
  const edit = (next: { a: string; b: string }) => set({ preset: 'custom', customA: next.a, customB: next.b })

  const permutations = useMemo(() => minhashPermutations(keyFromPath(0, values.seed), MAX_HASHES), [values.seed])

  const stats = useMemo(() => {
    const sa = getShingles(a, values.k, values.unit)
    const sb = getShingles(b, values.k, values.unit)
    const exactJaccard = jaccard(sa, sb)

    // MinHash: the fraction of the first K permutations whose minimum hash agrees
    const first = { a: permutations.a.subarray(0, values.K), b: permutations.b.subarray(0, values.K) }
    const minhashEstimate = minhashJaccard(minhash(sa, first), minhash(sb, first))

    // SimHash: 64-bit fingerprints of the token lists, compared by Hamming distance
    const hammingDist = hammingDistance64(simhash(tokenize(a)), simhash(tokenize(b)))
    const simhashSimilarity = 1 - hammingDist / 64

    return {
      saSize: sa.size,
      sbSize: sb.size,
      jaccard: exactJaccard,
      minhashEstimate,
      hammingDist,
      simhashSimilarity,
    }
  }, [a, b, values.k, values.unit, values.K, permutations])

  const activeSimilarity = values.method === 'minhash' ? stats.minhashEstimate : stats.simhashSimilarity
  const isDuplicate = activeSimilarity >= values.threshold

  // LSH S-curves for MinHash (b bands of r rows such that b*r = K)
  const lshCurves = useMemo(() => {
    const r = 4
    const b = Math.max(1, Math.floor(values.K / r))
    const xs = Array.from({ length: 101 }, (_, i) => i / 100)
    // P(collision) = 1 - (1 - s^r)^b
    const ys = xs.map((s) => 1 - Math.pow(1 - Math.pow(s, r), b))
    return { xs, ys, b, r }
  }, [values.K])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `LSH S-curve (${lshCurves.b} bands × ${lshCurves.r} rows)`,
              x: lshCurves.xs,
              y: lshCurves.ys,
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'active pair similarity',
              x: [activeSimilarity, activeSimilarity],
              y: [0, 1],
              colour: t.tab1,
              dash: 'dashed',
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'LSH candidate selection probability',
          x: { label: 'similarity $s$', limits: [0, 1] },
          y: { label: 'probability of candidate collision', limits: [0, 1] },
        },
      ),
    [lshCurves, activeSimilarity, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Near-duplicate detection with MinHash and SimHash"
      caption="Two texts, a preset or your own (editing either box switches to the custom example), are compared through their sets of $k$-shingles. MinHash estimates the Jaccard similarity of the sets as the fraction of $K$ random permutations on which their minimum hashes agree; SimHash compresses the tokens into a 64-bit fingerprint whose share of agreeing bits tracks cosine similarity. The blue S-curve is the probability that locality-sensitive hashing (LSH) makes a pair of similarity $s$ a candidate, $1 - (1 - s^r)^b$, with $r = 4$ rows in each of $b = K / 4$ bands; the orange dashed line marks the pair's similarity under the chosen method. Drag the green threshold line to set the similarity above which the pair counts as a near-duplicate."
      controls={
        <>
          <Select label="example" value={values.preset} options={PRESET_OPTIONS} onChange={(v) => set({ preset: v })} />
          <Select label="method" value={values.method} options={METHOD_OPTIONS} onChange={(v) => set({ method: v })} />
          <Select label="shingle unit" value={values.unit} options={UNIT_OPTIONS} onChange={(v) => set({ unit: v })} />
          <NumberField
            label="shingle length $k$"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="hashes / bits $K$"
            value={values.K}
            onChange={(v) => set({ K: v })}
            min={4}
            max={MAX_HASHES}
            step={4}
            integer
          />
          <NumberField
            label="duplicate threshold"
            value={values.threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.1}
            max={0.9}
            step={0.02}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'true Jaccard $J$', value: stats.jaccard.toFixed(3) },
        {
          label: values.method === 'minhash' ? 'MinHash estimate' : 'SimHash similarity',
          value: activeSimilarity.toFixed(3),
        },
        { label: 'decision', value: isDuplicate ? 'near-duplicate' : 'distinct' },
      ]}
    >
      <div className="flex flex-col gap-3">
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="space-y-1 text-xs text-muted-foreground">
            text A
            <Textarea
              value={a}
              onChange={(e) => edit({ a: e.target.value, b })}
              className="min-h-10 font-mono text-sm text-foreground"
            />
          </label>
          <label className="space-y-1 text-xs text-muted-foreground">
            text B
            <Textarea
              value={b}
              onChange={(e) => edit({ a, b: e.target.value })}
              className="min-h-10 font-mono text-sm text-foreground"
            />
          </label>
        </div>
        <ResponsiveChart
          aspect={2}
          narrowAspect={1.4}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={values.threshold}
              onChange={(x) => set({ threshold: x })}
              min={0.1}
              max={0.9}
              step={0.02}
              label="threshold"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
