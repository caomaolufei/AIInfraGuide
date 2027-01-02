import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';

const repo = process.env.GITHUB_REPOSITORY;
const marker = '<!-- aiinfraguide-pr-preview -->';

function api(path, ...args) {
  return JSON.parse(execFileSync('gh', ['api', `repos/${repo}/${path}`, ...args],
    { encoding: 'utf8', maxBuffer: 32 << 20 }));
}

function list(path) {
  return api(path, '--paginate', '--slurp').flat();
}

export function changedPages(files, entries, dir) {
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

    const path = decodeURIComponent(entry.path);
    if (!/^\/([^/]+\/)*$/.test(path) || /[\\?#\x00-\x1f]/.test(path) ||
        path.split('/').some(part => part === '..' || part === '.')) continue;
    if (!existsSync(`${dir}${path}index.html`)) continue;
    const title = entry.title || (path === '/' ? '首页' : path);
    pages.set(path, { path, title });
  }
  return [...pages.values()];
}

function collect() {
  // Each deployment replaces the whole site. Only restore builds of current, same-repo heads.
  const previews = [];
  for (const { number, head, base } of list('pulls?state=open&base=main&per_page=100')) {
    if (head.repo?.id !== base.repo.id) continue;
    const name = `preview-${number}`;
    const { artifacts } = api(`actions/artifacts?name=${name}&per_page=100`);
    const artifact = artifacts.find(({ expired, workflow_run: run }) => !expired &&
      run?.head_repository_id === base.repo.id && run.head_branch === head.ref && run.head_sha === head.sha);
    if (!artifact) continue;
    const run = api(`actions/runs/${artifact.workflow_run.id}`);
    if (run.event !== 'pull_request' || run.path !== '.github/workflows/preview.yml' ||
        run.conclusion !== 'success') continue;

    const dir = `dist/pr/${number}`;
    execFileSync('gh', ['run', 'download', String(run.id), '--repo', repo, '--name', name, '--dir', dir]);
    if (!existsSync(`${dir}/index.html`)) throw new Error(`Missing homepage for PR #${number}`);
    const index = `${dir}/preview-pages.jsonl`;
    const entries = readFileSync(index, 'utf8').trim().split('\n').map(JSON.parse);
    unlinkSync(index);
    const pages = changedPages(list(`pulls/${number}/files?per_page=100`), entries, dir);
    writeFileSync(`${dir}/preview-commit.txt`, head.sha);
    previews.push({ number, sha: head.sha, count: pages.length, pages: pages.slice(0, 25) });
  }
  appendFileSync(process.env.GITHUB_OUTPUT, `previews=${JSON.stringify(previews)}\n`);
}

export function commentBody(url, { sha, count, pages }) {
  const lines = [marker, `🚀 预览部署完成！[打开预览站](${url}) · \`${sha.slice(0, 7)}\``, ''];
  lines.push(count ? `✨ 本 PR 改动了 ${count} 个页面` : '本次改动没有可单独预览的页面。', '');
  for (const { path, title } of pages) {
    const label = title.slice(0, 160).replace(/\s+/g, ' ')
      .replace(/[\\[\]`*~_<>]/g, '\\$&').replaceAll('@', '&#64;');
    const route = path.slice(1).split('/').map(encodeURIComponent).join('/')
      .replaceAll('(', '%28').replaceAll(')', '%29');
    lines.push(`- [${label}](${url}${route})`);
  }
  if (count > pages.length) lines.push('', `仅列出前 ${pages.length} 个页面。`);
  return lines.join('\n').trim();
}

function update(number, body, create = true) {
  const endpoint = `issues/${number}/comments`;
  const old = list(`${endpoint}?per_page=100`).find(c =>
    c.user.login === 'github-actions[bot]' && c.body?.startsWith(marker));
  if (old && old.body !== body) api(`issues/comments/${old.id}`, '-X', 'PATCH', '-f', `body=${body}`);
  if (!old && create) api(endpoint, '-X', 'POST', '-f', `body=${body}`);
}

async function comment(preview) {
  const { number, sha } = preview;
  const url = `${process.env.SITE_URL.replace(/\/$/, '')}/pr/${number}/`;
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
