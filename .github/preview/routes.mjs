import { appendFileSync } from 'node:fs';

export async function onRequest({ props, url }, next) {
  const response = await next();
  if (!response.headers.get('content-type')?.includes('text/html')) return response;

  // Use the slug Astro actually rendered, including custom slugs and module aliases.
  const base = import.meta.env.BASE_URL;
  if (props.filePath) {
    const entry = { source: props.filePath, path: url.pathname.slice(base.length), title: props.data.title };
    appendFileSync('dist/preview-pages.jsonl', JSON.stringify(entry) + '\n');
  }

  // Markdown also contains absolute links and root-relative image paths.
  const html = (await response.text())
    .replace('<head>', '<head><meta name="robots" content="noindex, nofollow">')
    .replace(/\b(href|src)=(["'])(?:https:\/\/caomaolufei\.github\.io)?\/AIInfraGuide\/(?!pr\/\d+\/)/g,
      `$1=$2${base}/`);
  return new Response(html, response);
}
