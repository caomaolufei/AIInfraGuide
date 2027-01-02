import config from '../../astro.config.mjs';

// Only the PR workflow loads this configuration. The production build stays unchanged.
const { PREVIEW_PR: number, PREVIEW_VERSION: version } = process.env;
if (!/^[1-9]\d*$/.test(number) || !/^[a-f0-9]{12}-[a-f0-9]{12}-[a-f0-9]{24}$/.test(version)) {
  throw new Error('Invalid preview PR or version');
}
const base = `${config.base}/pr/${number}/${version}`;

export default {
  ...config,
  base,
  redirects: Object.fromEntries(Object.entries(config.redirects).map(([from, to]) =>
    [from, to.replace(config.base + '/', base + '/')])),
  integrations: [...config.integrations, {
    name: 'pr-preview',
    hooks: {
      'astro:config:setup'({ addMiddleware }) {
        addMiddleware({ entrypoint: './.github/preview/routes.mjs', order: 'post' });
      },
    },
  }],
};
