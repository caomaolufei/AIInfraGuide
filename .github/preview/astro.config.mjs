import config from '../../astro.config.mjs';

// Only the PR workflow loads this configuration. The production build stays unchanged.
const number = process.env.PREVIEW_PR;
if (!/^[1-9]\d*$/.test(number)) throw new Error('Missing or invalid PREVIEW_PR');
const base = `${config.base}/pr/${number}`;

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
