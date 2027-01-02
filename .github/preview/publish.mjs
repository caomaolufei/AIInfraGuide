import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';

const repo = process.env.GITHUB_REPOSITORY;
export const marker = '<!-- aiinfraguide-pr-preview -->';

function api(path, ...args) {
  return JSON.parse(execFileSync('gh', ['api', `repos/${repo}/${path}`, ...args],
    { encoding: 'utf8', maxBuffer: 32 << 20 }));
}

function list(path) {
  return api(path, '--paginate', '--slurp').flat();
}

export function changedPages(files, entries, built) {
  const routes = new Map();
  for (const { source, path, title } of entries) {
    // Guides also have a generic alias. Prefer the module page with its own sidebar.
    if (!routes.has(source) || !path.startsWith('/guides/')) routes.set(source, { path, title });
  }

  const pages = new Map();
  for (const { filename, status } of files) {
    if (status === 'removed') continue;
    let entry = routes.get(filename);
    const page = /^src\/pages\/([^\[\]]+)\.astro$/.exec(filename);
    if (page) entry = { path: `/${page[1]}/`.replace(/\/index\/$/, '/') };
    if (!entry) continue;

    let path;
    try { path = decodeURIComponent(entry.path); } catch { continue; }
    if (!/^\/([^/]+\/)*$/.test(path) || /[\\?#\x00-\x1f]/.test(path) ||
        path.split('/').some(part => part === '..' || part === '.')) continue;
    if (!built(path)) continue;
    const title = entry.title || (path === '/' ? '首页' : path);
    pages.set(path, { path, title });
  }
  return [...pages.values()];
}

export function matchesHead({ expired, expires_at, workflow_run: run }, { head, base }, now = Date.now()) {
  return !expired && Date.parse(expires_at) > now && head.repo?.id === base.repo.id &&
    run?.head_repository_id === base.repo.id && run.head_branch === head.ref && run.head_sha === head.sha;
}

export function previewVersion(root, sha) {
  const [folder, extra] = readdirSync(root, { withFileTypes: true });
  if (extra || !folder?.isDirectory() || !/^[a-f0-9]{12}-[a-f0-9]{12}-[a-f0-9]{24}$/.test(folder.name) ||
      !folder.name.startsWith(sha.slice(0, 12) + '-')) throw new Error('Unexpected preview directory');
  return folder.name;
}

function collect() {
  // Each deployment replaces the whole site. Only restore builds of current, same-repo heads.
  const previews = [];
  let nextExpiry = Infinity;
  for (const { number, head, base } of list('pulls?state=open&base=main&per_page=100')) {
    if (head.repo?.id !== base.repo.id) continue;
    const name = `preview-${number}-${head.sha}`;
    const { artifacts } = api(`actions/artifacts?name=${name}&per_page=100`);
    const artifact = artifacts.filter(a => matchesHead(a, { head, base })).sort((a, b) => b.id - a.id)[0];
    const run = artifact && api(`actions/runs/${artifact.workflow_run.id}`);
    if (run?.event !== 'pull_request' || run.path !== '.github/workflows/preview.yml' ||
        run.conclusion !== 'success') {
      previews.push({ number, sha: head.sha });
      continue;
    }

    const root = `dist/pr/${number}`;
    execFileSync('gh', ['run', 'download', String(run.id), '--repo', repo, '--name', name, '--dir', root]);
    const version = previewVersion(root, head.sha);
    const dir = `${root}/${version}`;
    if (!existsSync(`${dir}/index.html`)) throw new Error(`Missing homepage for PR #${number}`);
    const index = `${dir}/preview-pages.jsonl`;
    const entries = readFileSync(index, 'utf8').trim().split('\n').map(JSON.parse);
    unlinkSync(index);
    const pages = changedPages(list(`pulls/${number}/files?per_page=100`), entries,
      path => existsSync(`${dir}${path}index.html`));
    writeFileSync(`${dir}/preview-commit.txt`, head.sha);
    const expires = Math.floor(Date.parse(artifact.expires_at) / 1000);
    nextExpiry = Math.min(nextExpiry, expires);
    previews.push({ number, sha: head.sha, version, expires, count: pages.length, pages: pages.slice(0, 25) });
  }
  // The scheduler only needs a timestamp, never a public list of preview URLs.
  if (Number.isFinite(nextExpiry)) writeFileSync('dist/pr/next-expiry.txt', String(nextExpiry));
  appendFileSync(process.env.GITHUB_OUTPUT, `previews=${JSON.stringify(previews)}\n`);
}

export function commentBody(url, { sha, count, pages, expires }) {
  const date = new Date(expires * 1000).toISOString().slice(0, 16).replace('T', ' ');
  const lines = [marker, `🚀 预览部署完成！[打开预览站](${url}) · \`${sha.slice(0, 12)}\``, ''];
  lines.push(count ? `✨ 本 PR 改动了 ${count} 个页面` : '本次改动没有可单独预览的页面。', '');
  for (const { path, title } of pages) {
    const label = title.slice(0, 160).replace(/\s+/g, ' ')
      .replace(/[\\[\]`*~_<>]/g, '\\$&').replaceAll('@', '&#64;');
    const route = path.slice(1).split('/').map(encodeURIComponent).join('/')
      .replaceAll('(', '%28').replaceAll(')', '%29');
    lines.push(`- [${label}](${url}${route})`);
  }
  if (count > pages.length) lines.push('', `仅列出前 ${pages.length} 个页面。`);
  lines.push('', `预览将在 ${date} UTC 后自动清理。更新版本或关闭 PR 时，旧链接会提前失效。`);
  return lines.join('\n').trim();
}

export function findComment(comments) {
  return comments.find(c => c.user.login === 'github-actions[bot]' && c.body?.startsWith(marker));
}

function update(number, body, create = true) {
  const endpoint = `issues/${number}/comments`;
  const old = findComment(list(`${endpoint}?per_page=100`));
  if (old && old.body !== body) api(`issues/comments/${old.id}`, '-X', 'PATCH', '-f', `body=${body}`);
  if (!old && create) api(endpoint, '-X', 'POST', '-f', `body=${body}`);
}

async function comment(preview) {
  const { number, sha, version } = preview;
  if (!version) {
    const pr = api(`pulls/${number}`);
    if (pr.state === 'open' && pr.head.sha === sha) {
      update(number, `${marker}\n旧版预览已下线。推送新提交或重新运行预览工作流可生成新链接。`, false);
    }
    return;
  }
  const url = `${process.env.SITE_URL.replace(/\/$/, '')}/pr/${number}/${version}/`;
  // Wait for Pages to serve this revision before advertising it.
  for (let i = 0; i < 12; i++) {
    const response = await fetch(`${url}preview-commit.txt?v=${sha}`,
      { signal: AbortSignal.timeout(8000), redirect: 'error' }).catch(() => null);
    if (response?.ok && (await response.text()).trim() === sha) {
      const pr = api(`pulls/${number}`);
      if (pr.state === 'open' && pr.head.sha === sha) update(number, commentBody(url, preview));
      return;
    }
    await delay(5000);
  }
  throw new Error(`Preview not live at ${url} for ${sha}`);
}

if (process.argv[2] === 'collect') collect();
if (process.argv[2] === 'comment') {
  for (const preview of JSON.parse(process.env.PREVIEWS)) await comment(preview);
  const closed = Number(process.env.CLOSED_PR);
  if (closed && api(`pulls/${closed}`).state === 'closed') {
    update(closed, `${marker}\n此 PR 已关闭，预览已下线。`, false);
  }
}
