/**
 * Render note pages in headless Chrome and report crashes, failed figures and maths errors.
 *
 *   node scripts/render-check.ts <slug> [<slug> ...]      # against the dev server on --port (default 5180)
 *   node scripts/render-check.ts --port 5173 matrix-profile
 *   node scripts/render-check.ts '/browse?c=maths'           # any page path, with a leading slash
 *   node scripts/render-check.ts --save /tmp/dom k-means   # also write each page's DOM to <dir>/<slug>.html
 *   node scripts/render-check.ts --shot /tmp/png --height 3000 --width 800 k-means   # also save a PNG per page
 *   node scripts/render-check.ts --shot /tmp/png --scheme light k-means             # screenshot in light or dark
 *   node scripts/render-check.ts --figures /tmp/figs k-means   # also save one PNG per figure (<slug>--NN.png)
 *
 * This is the only sanctioned way to render pages headlessly. Pages run one at a time, and each Chrome is killed after
 * a hard timeout: `--virtual-time-budget` alone can wait forever on the dev server's open HMR socket, and ad-hoc loops
 * without a kill left browsers stalled for an hour. A timeout is reported as such, never retried.
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const TIMEOUT_MS = 30_000

const args = process.argv.slice(2)
let port = 5180
let save: string | undefined
let shot: string | undefined
let figures: string | undefined
let height = 2400
let width = 1400
let scheme: 'light' | 'dark' | undefined
const slugs: string[] = []
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--port') port = Number(args[++i])
  else if (args[i] === '--save') save = args[++i]
  else if (args[i] === '--shot') shot = args[++i]
  else if (args[i] === '--figures') figures = args[++i]
  else if (args[i] === '--height') height = Number(args[++i])
  else if (args[i] === '--width') width = Number(args[++i])
  else if (args[i] === '--scheme') scheme = args[++i] as 'light' | 'dark'
  else slugs.push(args[i])
}
if (slugs.length === 0) {
  console.error('usage: node scripts/render-check.ts [--port N] <slug> [<slug> ...]')
  process.exit(2)
}

type Result = { html: string; timedOut: boolean }

function dump(url: string): Promise<Result> {
  const profile = mkdtempSync(join(tmpdir(), 'render-check-'))
  return new Promise((resolve) => {
    const chrome = spawn(
      CHROME,
      [
        '--headless=new',
        '--disable-gpu',
        `--user-data-dir=${profile}`,
        '--window-size=1400,20000',
        '--virtual-time-budget=10000',
        '--dump-dom',
        url,
      ],
      { stdio: ['ignore', 'pipe', 'ignore'] },
    )
    let html = ''
    let timedOut = false
    // Chrome often stays alive after printing the DOM, so a complete document ends the run.
    chrome.stdout.on('data', (chunk: Buffer) => {
      html += chunk.toString()
      if (html.includes('</html>')) chrome.kill('SIGKILL')
    })
    const timer = setTimeout(() => {
      timedOut = true
      chrome.kill('SIGKILL')
    }, TIMEOUT_MS)
    chrome.on('close', () => {
      clearTimeout(timer)
      rmSync(profile, { recursive: true, force: true })
      resolve({ html, timedOut })
    })
  })
}

/** A PNG of the first `height` pixels of the page, under the same hard timeout. */
function screenshot(url: string, file: string): Promise<boolean> {
  const profile = mkdtempSync(join(tmpdir(), 'render-check-'))
  return new Promise((resolve) => {
    const chrome = spawn(
      CHROME,
      [
        '--headless=new',
        '--disable-gpu',
        '--hide-scrollbars',
        // Blink's preferred colour scheme: 0 is dark, 1 is light. The site follows it unless a theme is stored.
        ...(scheme ? [`--blink-settings=preferredColorScheme=${scheme === 'dark' ? 0 : 1}`] : []),
        `--user-data-dir=${profile}`,
        `--window-size=${width},${height}`,
        '--virtual-time-budget=10000',
        `--screenshot=${file}`,
        url,
      ],
      { stdio: 'ignore' },
    )
    // Chrome may linger after writing the file; poll for it and kill on sight.
    const poll = setInterval(() => existsSync(file) && chrome.kill('SIGKILL'), 250)
    const timer = setTimeout(() => chrome.kill('SIGKILL'), TIMEOUT_MS)
    chrome.on('close', () => {
      clearInterval(poll)
      clearTimeout(timer)
      rmSync(profile, { recursive: true, force: true })
      resolve(existsSync(file))
    })
  })
}

/**
 * One PNG per top-level `<figure>` (frame, controls, readouts and caption) of a page, through the DevTools protocol on
 * Node's built-in WebSocket. The window is tall enough that every figure is laid out and in view, so figures that
 * wait to be visible still draw. The page gets `settle` ms after its load event; Chrome is killed on finishing or at the
 * hard timeout. Returns the number of figures saved, or -1 on a timeout or protocol failure.
 */
function figureShots(url: string, dir: string, stem: string, settle = 8000): Promise<number> {
  const profile = mkdtempSync(join(tmpdir(), 'render-check-'))
  return new Promise((resolve) => {
    const chrome = spawn(
      CHROME,
      [
        '--headless=new',
        '--disable-gpu',
        '--hide-scrollbars',
        ...(scheme ? [`--blink-settings=preferredColorScheme=${scheme === 'dark' ? 0 : 1}`] : []),
        `--user-data-dir=${profile}`,
        `--window-size=${width},16000`,
        '--remote-debugging-port=0',
        'about:blank',
      ],
      { stdio: ['ignore', 'ignore', 'pipe'] },
    )
    let done = false
    let ws: WebSocket | undefined
    const finish = (n: number) => {
      if (done) return
      done = true
      clearTimeout(timer)
      ws?.close()
      chrome.kill('SIGKILL')
      resolve(n)
    }
    const timer = setTimeout(() => finish(-1), TIMEOUT_MS * 2)
    chrome.on('close', () => {
      rmSync(profile, { recursive: true, force: true })
      finish(-1)
    })
    let err = ''
    let started = false
    chrome.stderr.on('data', async (chunk: Buffer) => {
      err += chunk.toString()
      const m = /DevTools listening on (ws:\/\/[^\s]+)/.exec(err)
      if (!m || started) return
      started = true
      const httpBase = m[1]!.replace(/^ws:/, 'http:').replace(/\/devtools\/browser\/.*$/, '')
      try {
        const target = (await (await fetch(`${httpBase}/json/new?about:blank`, { method: 'PUT' })).json()) as {
          webSocketDebuggerUrl: string
        }
        const socket = new WebSocket(target.webSocketDebuggerUrl)
        ws = socket
        let id = 0
        const pending = new Map<number, (r: { result?: any; error?: unknown }) => void>()
        const waiters: Array<{ method: string; fn: () => void }> = []
        socket.onmessage = (ev) => {
          const msg = JSON.parse(String(ev.data))
          if (msg.id !== undefined) pending.get(msg.id)?.(msg)
          else for (const w of waiters.filter((w) => w.method === msg.method)) w.fn()
        }
        const send = (method: string, params: object = {}) =>
          new Promise<any>((res, rej) => {
            const k = ++id
            pending.set(k, (r) => (r.error ? rej(new Error(JSON.stringify(r.error))) : res(r.result)))
            socket.send(JSON.stringify({ id: k, method, params }))
          })
        await new Promise((r) => (socket.onopen = r))
        await send('Page.enable')
        const loaded = new Promise<void>((r) => waiters.push({ method: 'Page.loadEventFired', fn: r }))
        await send('Page.navigate', { url })
        await loaded
        await new Promise((r) => setTimeout(r, settle))
        const { result } = await send('Runtime.evaluate', {
          returnByValue: true,
          expression: `[...document.querySelectorAll('figure')].filter((f) => !f.parentElement?.closest('figure'))
            .map((f) => { const r = f.getBoundingClientRect(); return [r.x, r.y + scrollY, r.width, r.height] })
            .filter(([, , w, h]) => w > 0 && h > 0)`,
        })
        const boxes = result.value as number[][]
        mkdirSync(dir, { recursive: true })
        for (const [i, [x, y, w, h]] of boxes.entries()) {
          const shot = await send('Page.captureScreenshot', {
            format: 'png',
            captureBeyondViewport: true,
            clip: { x, y, width: w, height: h, scale: 1 },
          })
          writeFileSync(join(dir, `${stem}--${String(i).padStart(2, '0')}.png`), Buffer.from(shot.data, 'base64'))
        }
        finish(boxes.length)
      } catch (e) {
        if (process.env.RENDER_DEBUG) console.error(e)
        finish(-1)
      }
    })
  })
}

const count = (html: string, pattern: RegExp) => html.match(pattern)?.length ?? 0

// Chrome shows its own error page (which has an <h1>) when nothing is listening, so check the server first.
const reachable = await fetch(`http://localhost:${port}/ai-field-notes/`).then(
  (r) => r.ok,
  () => false,
)
if (!reachable) {
  console.error(`no dev server on port ${port}: start one (make dev, or npx vite --port ${port}) and try again`)
  process.exit(2)
}

let failures = 0
for (const slug of slugs) {
  // A leading slash names a page path (e.g. /browse?c=maths) rather than a note slug.
  const page = slug.startsWith('/') ? slug.slice(1) : `n/${slug}`
  const { html, timedOut } = await dump(`http://localhost:${port}/ai-field-notes/${page}`)
  if (save) {
    mkdirSync(save, { recursive: true })
    writeFileSync(join(save, `${slug.replace(/[^\w-]/g, '_')}.html`), html)
  }
  if (shot) {
    mkdirSync(shot, { recursive: true })
    const file = join(shot, `${slug.replace(/[^\w-]/g, '_')}.png`)
    rmSync(file, { force: true })
    if (!(await screenshot(`http://localhost:${port}/ai-field-notes/${page}`, file)))
      console.log(`      no screenshot for ${slug}`)
  }
  const problems: string[] = []
  let figs = ''
  if (figures) {
    const n = await figureShots(
      `http://localhost:${port}/ai-field-notes/${page}`,
      figures,
      slug.replace(/[^\w-]/g, '_'),
    )
    if (n < 0) problems.push('figure screenshots timed out or failed')
    else figs = `, ${n} figures saved`
  }
  if (timedOut) problems.push(`timed out after ${TIMEOUT_MS / 1000} s`)
  else {
    if (!html.includes('id="root"')) problems.push('not the site (the server stopped, or Chrome showed an error page)')
    else if (/<h1[^>]*>Not found<\/h1>/.test(html)) problems.push('no such note')
    else if (/<h1[^>]*>Something went off by one<\/h1>/.test(html)) {
      // The route error boundary has a title of its own, so a crashed page would otherwise pass the check below.
      const message = /\b(\w*Error: [^<]{0,240})/.exec(html)?.[1]
      problems.push(`page crashed${message ? `: ${message}` : ''}`)
    } else if (!/<h1[^>]*>/.test(html)) problems.push('no title (page crashed or did not load)')
    const failed = count(html, /This figure failed to render/g)
    if (failed) problems.push(`${failed} failed figure(s)`)
    const maths = count(html, /katex-error/g)
    if (maths) problems.push(`${maths} maths error(s)`)
  }
  const charts = count(html, /_echarts_instance_/g)
  if (problems.length) failures++
  console.log(
    `${problems.length ? 'FAIL' : 'ok  '}  ${slug}  (${charts} charts${figs})${problems.length ? '  ' + problems.join('; ') : ''}`,
  )
}
process.exit(failures ? 1 : 0)
