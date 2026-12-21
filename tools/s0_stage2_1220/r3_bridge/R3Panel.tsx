import { useEffect, useState } from 'react'
import { LockKeyhole } from 'lucide-react'
import './R3Panel.css'

const MAX_AGE_MS = 2000
const STALE = '快照已过期，等待新数据'
type Fields = Record<string, unknown>
type Point = [number, number, number, number, number, number]
type View = { message: string; snapshot?: Fields }

function fields(value: unknown): Fields {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Fields : {}
}

function label(value: unknown) {
  return typeof value === 'string' ? value.trim() : ''
}

function valid(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function reading(value: unknown, unit = '') {
  return valid(value) ? Number(value.toFixed(2)) + unit : '—'
}

function reasons(data: Fields) {
  return Array.isArray(data.blocked) ? data.blocked.map(label).filter(Boolean) : []
}

function useSnapshot() {
  const [view, setView] = useState<View>({ message: '正在读取快照…' })
  useEffect(() => {
    let stopped = false
    let controller: AbortController | undefined
    let next: number, expire: number, timeout: number

    function replace(message: string, snapshot?: Fields) {
      window.clearTimeout(expire)
      setView({ message, snapshot })
    }

    async function poll() {
      const start = Date.now()
      controller = new AbortController()
      const { signal } = controller
      timeout = window.setTimeout(() => controller?.abort(), MAX_AGE_MS)
      let failure = '无法读取 R3 状态，正在重试'
      try {
        const response = await fetch('/api/sim2real/r3/status', {
          method: 'GET', mode: 'same-origin', redirect: 'error', cache: 'no-store', signal,
        })
        if (!response.ok) return replace('状态接口返回 HTTP ' + response.status)
        failure = '状态响应格式异常，等待有效的 JSON 快照'
        if (response.headers.get('content-type')?.split(';')[0].trim().toLowerCase() !== 'application/json') {
          return replace(failure)
        }
        const data = fields(await response.json())
        if (stopped || signal.aborted) return
        if (data.online === false || data.mode === 'offline') {
          return replace(['R3 离线', label(data.status), ...reasons(data)].filter(Boolean).join(' · '))
        }
        if (data.online !== true || (data.mode !== 'live' && data.mode !== 'replay')) return replace(failure)
        if (!valid(data.updated_ms)) return replace('无法确认快照时效，等待有效的更新时间')

        // The API reports age, not a timestamp. Include transit time conservatively.
        const remaining = MAX_AGE_MS - data.updated_ms - Math.max(0, Date.now() - start)
        if (remaining <= 0) return replace(STALE)
        replace(data.mode === 'live' ? '实机数据' : '回放数据（非实机）', data)
        expire = window.setTimeout(() => replace(STALE), remaining)
      } catch {
        if (!stopped) replace(signal.aborted ? '读取超时，正在重试' : failure)
      } finally {
        window.clearTimeout(timeout)
        if (!stopped) next = window.setTimeout(poll, Math.max(100, 1000 - (Date.now() - start)))
      }
    }

    void poll()
    return () => {
      stopped = true
      controller?.abort()
      window.clearTimeout(timeout)
      window.clearTimeout(next)
      window.clearTimeout(expire)
    }
  }, [])
  return view
}

function isPoint(point: unknown): point is Point {
  return Array.isArray(point) && point.length === 6 && point.every((v, i) =>
    Number.isFinite(v) && (i < 3 || (v >= 0 && v <= 1)))
}

function Cloud({ points }: { points: unknown }) {
  if (!Array.isArray(points) || points.length !== 1024 || !points.every(isPoint)) {
    return <div className="r3-empty">{points == null ? '快照未附点云' : '点云格式异常，需 1024 个 XYZRGB 点'}</div>
  }
  const xs = points.map(p => p[0])
  const ys = points.map(p => p[1])
  const left = Math.min(...xs), right = Math.max(...xs)
  const bottom = Math.min(...ys), top = Math.max(...ys)
  const scale = Math.min(280 / Math.max(right - left, 0.001), 160 / Math.max(top - bottom, 0.001))
  const cx = left + (right - left) / 2, cy = bottom + (top - bottom) / 2
  if (!Number.isFinite(cx + cy) || !scale) return <div className="r3-empty">点云坐标异常</div>
  return (
    <figure className="r3-plot">
      <svg role="img" aria-label="W 坐标系点云俯视图，X 向右，Y 向上" viewBox="0 0 320 200">
        {points.slice().sort((a, b) => a[2] - b[2]).map(([x, y, , r, g, b], i) =>
          <circle key={i} cx={160 + (x - cx) * scale} cy={100 - (y - cy) * scale} r="1.6"
            fill={'rgb(' + [r, g, b].map(c => Math.round(c * 255)).join(',') + ')'} />)}
      </svg>
      <figcaption>W 俯视 · X → Y ↑ · 等比自适应<br />
        X {left.toFixed(3)} 至 {right.toFixed(3)} m　Y {bottom.toFixed(3)} 至 {top.toFixed(3)} m
      </figcaption>
    </figure>
  )
}

function Readings({ data }: { data: Fields }) {
  const camera = fields(data.camera)
  const joints = fields(data.joints)
  const policy = fields(data.policy)
  const calibration = fields(data.calibration)
  const blocked = reasons(data)
  const accepted = calibration.accepted === true ? '已验收' : calibration.accepted === false ? '未验收' : '待确认'
  const sha = label(policy.sha)
  return <>
    {blocked.length > 0 && <div className="r3-warning">阻断原因　{blocked.join(' · ')}</div>}
    {valid(policy.inference_ms) && policy.inference_ms > 20 &&
      <div className="r3-warning">本拍推理耗时超过 20 ms。离线回放可继续，实时隔离推理将锁停。</div>}
    {valid(policy.cmd_count) && policy.cmd_count > 0 &&
      <div className="r3-warning" role="alert">只读检查异常，报告的指令数为 {policy.cmd_count}</div>}
    <div className="r3-body">
      <Cloud points={data.cloud} />
      <dl className="r3-values">
        <dt>标定</dt><dd>{label(calibration.id) || '—'}　{accepted}</dd>
        <dt>相机</dt><dd>{reading(camera.points, ' 点')}　{reading(camera.hz, ' Hz')}　{valid(camera.brightness) ? '点云亮度 ' + reading(camera.brightness) : '画面亮度 ' + reading(camera.frame_luma)}</dd>
        <dt>帧龄</dt><dd>RGB {reading(camera.rgb_age_ms, ' ms')}　深度 {reading(camera.depth_age_ms, ' ms')}</dd>
        <dt>关节</dt><dd>臂 {reading(joints.arm_count)}　手 {reading(joints.hand_count)}　最大数据龄 {reading(joints.max_age_ms, ' ms')}</dd>
        <dt>策略</dt><dd title={sha}>SHA {sha.slice(0, 12) || '—'}　步数 {reading(policy.step)} / {reading(policy.total)}</dd>
        <dt>推理</dt><dd>{reading(policy.inference_ms, ' ms')}　已发送指令数 {reading(policy.cmd_count)}　超时 {reading(policy.overruns, ' 拍')}</dd>
      </dl>
    </div>
  </>
}

function Monitor() {
  const { message, snapshot } = useSnapshot()
  return <>
    <div role="status" className={snapshot?.mode === 'live' ? 'r3-source' : 'r3-warning'}>
      <strong>{message}</strong>
      {snapshot && <span>　{label(snapshot.status)}　快照返回时已生成 {reading(snapshot.updated_ms, ' ms')}</span>}
    </div>
    {snapshot && <Readings data={snapshot} />}
  </>
}

export function R3Panel() {
  const [active, setActive] = useState(false)
  return (
    <section className="r3-panel" aria-label="L4 R3 · D435 只读检查">
      <div className="r3-head">
        <h2>L4 R3 · D435 只读检查</h2>
        <strong className="r3-lock"><LockKeyhole size={15} aria-hidden="true" />禁写动作</strong>
        <button type="button" aria-expanded={active} onClick={() => setActive(!active)}>
          {active ? '停止查看' : '开始查看'}
        </button>
      </div>
      <div className="r3-note">每秒读取一次已有快照。下方的原有执行流程独立运行，不会切换到 R3。</div>
      {active && <Monitor />}
    </section>
  )
}

export default R3Panel
